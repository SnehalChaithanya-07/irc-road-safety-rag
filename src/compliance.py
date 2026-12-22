"""Step 5 - compliance checker: compare what the audit pipeline MEASURED with the IRC books.

Input : the CSV written by the road-safety pipeline (Combined/combined_code.py).
Output: one finding per rule -
   * PASS / FAIL against the threshold you configured in config.yaml (pipeline section)
   * the IRC clauses retrieved for that rule (code, clause, page) as evidence
   * a cross-check: does the configured threshold actually appear in the retrieved clause text?
     (plain text match - no language model involved, so no hallucinated numbers)

The final judgement stays with a person: the evidence is shown so it can be checked against the book.
Run:  python -m src.compliance data/sample/SAMPLE_synthetic_audit.csv
"""
import re
import sys
from collections import Counter

import pandas as pd

from . import config
from .retrieve import Retriever, cite

SIGN_RE = re.compile(r"ID:(\d+)\|([^|]+)\|H:([\d.]+)m\|D:([\d.]+)m")
COL_TIME, COL_INTEGRITY = "Timestamp (sec)", "Lane Integrity Status"
COL_KERB, COL_BARRIER = "Kerb Available", "Crash Barrier Available"
COL_RADIUS, COL_SEV = "Radius of Curvature (m)", "Curvature Severity"
COL_WIDTHS = "Tracked Lane Widths (m)"
COL_SIGNS = "Traffic Signs [ID|Class|Height|Dist]"


SIGN_COLS = ("ID", "Traffic Sign Class", "Height")      # newer export: one column per sign field


def load_audit(source):
    """Read a pipeline export: .csv or .xlsx, in either sign layout
    (packed 'Traffic Signs [ID|Class|Height|Dist]' column, or separate ID / Traffic Sign Class / Height / Distance)."""
    name = str(getattr(source, "name", source))
    if name.lower().endswith((".xlsx", ".xlsm", ".xls")):
        xl = pd.ExcelFile(source)
        df = xl.parse("Audit Data" if "Audit Data" in xl.sheet_names else xl.sheet_names[0])
    else:
        df = pd.read_csv(source)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in (COL_TIME, COL_RADIUS, COL_WIDTHS) if c not in df.columns]
    if COL_SIGNS not in df.columns and not set(SIGN_COLS) <= set(df.columns):
        missing.append("sign columns (packed 'Traffic Signs [...]' or ID / Traffic Sign Class / Height)")
    if missing:
        raise ValueError(f"Not a pipeline audit file - missing: {missing}")
    return df


def parse_widths(s):
    s = str(s)
    return [] if s.strip() in ("None", "nan", "") else [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]


def summarize(df):
    widths = [w for s in df[COL_WIDTHS] for w in parse_widths(s)]
    sign_rows = []
    if COL_SIGNS in df.columns:
        for t, s in zip(df[COL_TIME], df[COL_SIGNS]):
            for sid, cls, h, d in SIGN_RE.findall(str(s)):
                sign_rows.append({"time": t, "id": int(sid), "class": cls.strip(), "height": float(h), "dist": float(d)})
    else:
        for _, r in df.iterrows():
            h = pd.to_numeric(r.get("Height"), errors="coerce")
            sid = pd.to_numeric(r.get("ID"), errors="coerce")
            if pd.isna(h) or pd.isna(sid):
                continue
            d = pd.to_numeric(r.get("Distance"), errors="coerce")
            sign_rows.append({"time": r[COL_TIME], "id": int(sid), "class": str(r.get("Traffic Sign Class", "")).strip(),
                              "height": float(h), "dist": None if pd.isna(d) else float(d)})
    signs = pd.DataFrame(sign_rows)
    radius = pd.to_numeric(df[COL_RADIUS], errors="coerce")
    radius = radius[radius > 0]
    missing_items = Counter()
    for s in df.get(COL_INTEGRITY, []):
        s = str(s)
        if s.startswith("MISSING:"):
            missing_items.update(x.strip() for x in s[len("MISSING:"):].split(","))
    return {
        "frames": len(df),
        "duration_s": float(df[COL_TIME].max() - df[COL_TIME].min()) if len(df) else 0.0,
        "widths": widths,
        "signs": signs,
        "radius": radius,
        "severity": Counter(df[COL_SEV].astype(str)) if COL_SEV in df else Counter(),
        "kerb_pct": 100 * (df[COL_KERB] == "YES").mean() if COL_KERB in df else None,
        "barrier_pct": 100 * (df[COL_BARRIER] == "YES").mean() if COL_BARRIER in df else None,
        "missing_items": missing_items,
    }


UNIT_NUM_RE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?\s?(?:mm|km/h|kmph|km/hr|cm|m)\b")


def threshold_in_text(value, units, texts):
    num = re.escape(f"{value:g}")
    with_unit = re.compile(rf"(?<![\d.]){num}(?:\.0+)?\s?(?:{'|'.join(units)})\b")
    bare = re.compile(rf"(?<![\d.]){num}(?:\.0+)?(?![\d])(?!\.\d)")      # table cells: "(m) 3.75 3.5 3.75"
    for t in texts:
        if with_unit.search(t) or ("m" in units and "(m)" in t and bare.search(t)):
            return True
    return False


def evidence(retriever, query, k=4, code=None):
    res = retriever.search(query, k=k, code=code)
    hits = res["hits"]
    texts = [h["text"] for h in hits]
    cands = []
    for t in texts:
        for m in UNIT_NUM_RE.findall(t):
            m = re.sub(r"\s+", " ", m)
            if m not in cands:
                cands.append(m)
    return hits, texts, cands[:10]


def run_checks(df, retriever=None, cfg=None):
    cfg = cfg or config.load()
    p = cfg["pipeline"]
    r = retriever or Retriever(cfg["compliance"]["evidence_chunk_words"])
    s = summarize(df)
    out = []

    def finding(rid, title, status, measured, rule_text, query, code=None, value=None, units=None, note=""):
        hits, texts, cands = evidence(r, query, code=code)
        chk = None if value is None else threshold_in_text(value, units, texts)
        out.append({"id": rid, "title": title, "status": status, "measured": measured, "rule": rule_text,
                    "note": note, "query": query,
                    "evidence": [{"cite": cite(h), "heading": h["heading"], "text": h["text"]} for h in hits],
                    "values_in_evidence": cands, "threshold_found_in_evidence": chk})

    # 1. lane width
    w = s["widths"]
    if w:
        below = sum(x < p["min_lane_width_m"] for x in w)
        st = "PASS" if below == 0 else "FAIL"
        finding("lane_width", "Traffic lane width", st,
                f"min {min(w):.2f} m, median {sorted(w)[len(w)//2]:.2f} m; {below} of {len(w)} readings "
                f"({100*below/len(w):.0f}%) below threshold",
                f"Lane width >= {p['min_lane_width_m']:g} m (pipeline threshold)",
                "Table 4.3 Width of Carriageway width per lane Width (m) single lane multi-lane highways", code="IRC:73-2023",
                value=p["min_lane_width_m"], units=["m"])
    else:
        finding("lane_width", "Traffic lane width", "NO DATA", "no lane widths in the CSV", "", "lane width", code="IRC:73-2023")

    # 2. sign height
    sg = s["signs"]
    if len(sg):
        per = sg.groupby("id").agg(cls=("class", "first"), h=("height", "median"))
        bad = per[per["h"] < p["irc_min_sign_height_m"]]
        st = "PASS" if bad.empty else "FAIL"
        by_cls = per.groupby("cls")["h"].agg(["count", "min"])
        meas = f"{len(per)} signs tracked - " + "; ".join(
            f"{c or 'unknown'}: {int(r_['count'])} signs, lowest median height {r_['min']:.2f} m" for c, r_ in by_cls.iterrows())
        if not bad.empty:
            meas += f". {len(bad)} below threshold: " + ", ".join(
                f"ID {i} ({r_.cls}, {r_.h:.2f} m)" for i, r_ in list(bad.iterrows())[:8]) + (" ..." if len(bad) > 8 else "")
        finding("sign_height", "Traffic sign mounting height", st, meas,
                f"Sign height >= {p['irc_min_sign_height_m']:g} m (pipeline constant IRC_MIN_HEIGHT)",
                "height of sign above road surface level mounting lateral clearance", code="IRC:67-2012",
                value=p["irc_min_sign_height_m"], units=["m"],
                note="Check which height the book means (e.g. to the bottom edge of the sign) before trusting PASS/FAIL.")
    else:
        finding("sign_height", "Traffic sign mounting height", "NO DATA", "no signs in the CSV", "", "sign height", code="IRC:67-2012")

    # 3. curve radius
    rad = s["radius"]
    if len(rad):
        # very large radii mean "straight"; judge only real curves (< 2000 m)
        curves = rad[rad < 2000]
        below = int((curves < p["min_curve_radius_m"]).sum())
        st = "PASS" if below == 0 else "FAIL"
        finding("curve_radius", "Horizontal curve radius", st,
                f"{len(curves)} curve frames; minimum radius {curves.min():.0f} m; {below} frames below threshold"
                if len(curves) else "no curved sections detected",
                f"Radius >= {p['min_curve_radius_m']:g} m at design speed {p['design_speed_kmh']} km/h (pipeline threshold)",
                f"minimum radius of horizontal curve for design speed {p['design_speed_kmh']} km/h",
                value=p["min_curve_radius_m"], units=["m"],
                note="The book's minimum radius depends on design speed, superelevation and friction - compare with the table cited.")
    else:
        finding("curve_radius", "Horizontal curve radius", "NO DATA", "no radius values", "", "minimum radius horizontal curve")

    # 4. kerb and crash barrier availability (informational - presence rules are not a single number)
    finding("barrier_kerb", "Kerb and crash barrier availability", "INFO",
            f"kerb present in {s['kerb_pct']:.0f}% of frames; crash barrier present in {s['barrier_pct']:.0f}% of frames",
            "", "crash barrier provision requirement kerb on highways")

    # 4b. kerb and crash-barrier heights (newer exports only). Informational: no threshold is configured,
    # so the IRC clauses are shown for a person to compare. Units are assumed to be metres.
    def nums(col):
        if col not in df.columns:
            return []
        return [float(x) for v in df[col].dropna() for x in re.findall(r"\d+(?:\.\d+)?", str(v))]

    for col, rid, title, q in (("kerb_height", "kerb_height", "Kerb height",
                                "height of kerb above carriageway surface mm"),
                               ("Crash barrier_height", "barrier_height", "Crash barrier height",
                                "height of metal beam crash barrier above ground level mm")):
        v = nums(col)
        if v:
            v.sort()
            finding(rid, title, "INFO",
                    f"{len(v)} readings (assumed metres): min {v[0]:.2f}, median {v[len(v)//2]:.2f}, max {v[-1]:.2f}",
                    "", q)

    # 5. lane-feature integrity
    mi = s["missing_items"]
    finding("integrity", "Lane marking / feature integrity", "INFO" if not mi else "FAIL",
            "all expected features present in every frame" if not mi else
            "missing in some frames: " + ", ".join(f"{k} ({v} frames)" for k, v in mi.most_common()),
            "", "road marking edge line centre line continuity requirement", code="IRC:35-2015")
    return {"summary": s, "findings": out}


def print_report(res):
    s = res["summary"]
    print(f"Frames: {s['frames']}  duration: {s['duration_s']:.0f}s\n")
    for f in res["findings"]:
        print(f"[{f['status']}] {f['title']}\n    measured: {f['measured']}")
        if f["rule"]:
            print(f"    rule    : {f['rule']}")
        if f["threshold_found_in_evidence"] is not None:
            print("    threshold appears in cited clause text:", "yes" if f["threshold_found_in_evidence"] else "NO - verify")
        for e in f["evidence"][:3]:
            print(f"    evidence: {e['cite']}")
        print()


if __name__ == "__main__":
    print_report(run_checks(load_audit(sys.argv[1])))
