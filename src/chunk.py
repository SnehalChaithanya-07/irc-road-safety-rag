"""Step 2 - clause-aware chunking.

Reads data/processed/pages.jsonl and writes data/processed/chunks_w<N>.jsonl.
 * A new clause number (e.g. 5.5.6) starts a new unit, so a chunk never starts mid-clause.
 * Small neighbouring clauses are packed together up to max_words.
 * A clause longer than max_words is split at sentence boundaries with overlap.
 * Every table becomes its own chunk (split by rows, header repeated, only if huge).
 * Each chunk keeps code, title, clauses, section heading and pages for citations.
Run:  python -m src.chunk [max_words]
"""
import json
import os
import re
import sys

from . import config
from .extract import BOOKS

TITLES = {m["code"]: m["title"] for m in BOOKS.values()}

CLAUSE_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,3}){1,4})\.?(?:\s+(.*))?$")
SECTION_RE = re.compile(r"^(SECTION|CHAPTER|PART)\s*[:\-]?\s*(\d+|[IVX]+)\b", re.I)
TABLE_CAPTION_RE = re.compile(r"^\s*(table\s+[A-Za-z]?\d+[\w.\-]*.*)$", re.I)
SENT_SPLIT_RE = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\[])")


def words(s):
    return len(s.split())


def load_pages(path):
    by = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by.setdefault(r["code"], []).append(r)
    for rs in by.values():
        rs.sort(key=lambda r: (r["page"], r["kind"] != "text"))
    return by


def looks_like_clause(num, rest):
    """Reject numeric table rows such as '0.299 15' or '1.250 12' that look like clause numbers."""
    parts = num.split(".")
    if parts[0] == "0":
        return False
    if len(parts) >= 3 and (not rest or re.match(r"[A-Za-z(]", rest)):
        return True                       # 5.5.6 alone, or 5.5.6 followed by text
    return bool(rest) and bool(re.match(r"[A-Za-z(]", rest))    # 5.5 Heading / 5.5 Text


def is_heading(rest):
    """'10.1 General' style headings: short, no sentence punctuation at the end."""
    if not rest:
        return True
    if re.search(r"\b(shall|should|may|must|is|are|will|can)\b", rest):
        return False                      # a wrapped sentence, not a heading
    return len(rest) <= 90 and not rest.rstrip().endswith((".", ";", ",")) and rest[0].isupper()


def build_units(text_records):
    """Turn page text into units: dicts with clause, heading, page, lines."""
    units, cur = [], None
    heading, section = "", ""
    pending_section_title = False

    def flush():
        nonlocal cur
        if cur and cur["lines"]:
            units.append(cur)
        cur = None

    for rec in text_records:
        page = rec["page"]
        lines = rec["text"].splitlines()
        for ln in lines:
            if pending_section_title:
                section = f"{section}: {ln}".strip()
                pending_section_title = False
                heading = section
                continue
            ms = SECTION_RE.match(ln)
            if ms and len(ln) < 40:
                flush()
                section = ln.strip()
                pending_section_title = True
                continue
            m = CLAUSE_RE.match(ln)
            if m and not looks_like_clause(m.group(1), (m.group(2) or "").strip()):
                m = None
            if m:
                num, rest = m.group(1), (m.group(2) or "").strip()
                if is_heading(rest):
                    flush()
                    heading = f"{num} {rest}".strip()
                    cur = {"clause": num, "heading": heading, "page": page, "lines": [], "lpages": [], "head_only": True}
                    continue
                flush()
                cur = {"clause": num, "heading": heading, "page": page, "lines": [rest], "lpages": [page]}
                continue
            if cur is None:
                cur = {"clause": None, "heading": heading, "page": page, "lines": [], "lpages": []}
            cur["lines"].append(ln)
            cur["lpages"].append(page)
            cur["page_end"] = page
        # a unit may continue onto the next page: keep it open
    flush()
    for u in units:
        u.setdefault("page_end", u["page"])
        u.pop("head_only", None)
    return units


def split_tokens(tokens, max_words, overlap):
    """Split a long clause into chunks at sentence ends. tokens = [(word, page), ...].
    Returns [(text, first_page, last_page)] so each chunk cites its own pages."""
    spans, start = [], 0
    for i, (w, _) in enumerate(tokens):
        nxt = tokens[i + 1][0] if i + 1 < len(tokens) else ""
        if i == len(tokens) - 1 or (w[-1] in ".;:" and (nxt[:1].isupper() or nxt[:1] in ("(", "["))):
            spans.append((start, i + 1))
            start = i + 1
    flat = []                               # no sentence breaks (OCR runs, number lists): word windows
    for a, b in spans:
        while b - a > max_words:
            flat.append((a, a + max_words))
            a += max_words
        flat.append((a, b))
    chunks, cur, cw = [], [], 0
    for a, b in flat:
        if cur and cw + (b - a) > max_words:
            chunks.append((cur[0][0], cur[-1][1]))
            keep, kw = [], 0
            for sp in reversed(cur):            # carry the tail over as overlap
                if kw + (sp[1] - sp[0]) > overlap:
                    break
                keep.insert(0, sp)
                kw += sp[1] - sp[0]
            cur, cw = keep, kw
        cur.append((a, b))
        cw += b - a
    if cur:
        chunks.append((cur[0][0], cur[-1][1]))
    return [(" ".join(w for w, _ in tokens[a:b]), tokens[a][1], tokens[b - 1][1]) for a, b in chunks]


def pack_units(units, max_words, overlap):
    chunks, buf = [], None

    def emit():
        nonlocal buf
        if buf and buf["body"].strip():
            chunks.append(buf)
        buf = None

    for u in units:
        body = "\n".join(u["lines"]).strip()
        label = (u["clause"] + " ") if u["clause"] else ""
        body_full = (label + body).strip() if body else ""
        if not body_full:
            continue
        w = words(body_full)
        if w > max_words:
            emit()
            toks = [(w, u["page"]) for w in label.split()]
            for ln, pg in zip(u["lines"], u["lpages"]):
                toks += [(w, pg) for w in ln.split()]
            for part, p0, p1 in split_tokens(toks, max_words, overlap):
                chunks.append({"clauses": [u["clause"]] if u["clause"] else [], "heading": u["heading"],
                               "page": p0, "page_end": p1, "body": part})
            continue
        top = u["clause"].split(".")[0] if u["clause"] else None
        if buf and (words(buf["body"]) + w > max_words or (top and buf["top"] and top != buf["top"])):
            emit()
        if buf is None:
            buf = {"clauses": [], "heading": u["heading"], "page": u["page"], "page_end": u["page_end"],
                   "body": "", "top": top}
        buf["top"] = buf["top"] or top
        buf["body"] += ("\n" if buf["body"] else "") + body_full
        buf["page_end"] = max(buf["page_end"], u["page_end"])
        if u["clause"]:
            buf["clauses"].append(u["clause"])
    emit()
    return chunks


def table_chunks(rec, caption, max_words):
    lines = rec["text"].splitlines()
    header, rows = lines[:2], lines[2:]
    parts, cur = [], []
    for r in rows:
        if cur and words("\n".join(header + cur + [r])) > max_words * 2:
            parts.append(cur)
            cur = []
        cur.append(r)
    if cur or not parts:
        parts.append(cur)
    return [{"clauses": [], "heading": caption or "Table", "page": rec["page"], "page_end": rec["page"],
             "body": "\n".join(header + p)} for p in parts]


def page_caption(text_by_page, page):
    for ln in text_by_page.get(page, "").splitlines():
        m = TABLE_CAPTION_RE.match(ln)
        if m and len(ln) < 160:
            return m.group(1).strip()
    return ""


def clause_label(cl):
    if not cl:
        return ""
    return cl[0] if len(cl) == 1 else f"{cl[0]}-{cl[-1]}"


def main(max_words=None):
    if max_words is None:
        max_words = int(sys.argv[1]) if len(sys.argv) > 1 else config.load()["chunking"]["max_words"]
    overlap = config.load()["chunking"]["overlap_words"]
    by = load_pages(os.path.join(config.PROCESSED, "pages.jsonl"))
    out_path = config.chunks_path(max_words)
    n = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for code, recs in by.items():
            texts = [r for r in recs if r["kind"] == "text"]
            text_by_page = {r["page"]: r["text"] for r in texts}
            chs = [dict(c, kind="text") for c in pack_units(build_units(texts), max_words, overlap)]
            for t in (r for r in recs if r["kind"] == "table"):
                chs += [dict(c, kind="table") for c in table_chunks(t, page_caption(text_by_page, t["page"]), max_words)]
            for t in (r for r in recs if r["kind"] == "ocr_page"):     # tables that exist only as images
                cap = page_caption(text_by_page, t["page"]) or page_caption({t["page"]: t["text"]}, t["page"])
                toks = [(w, t["page"]) for w in ("[OCR of table page] " + t["text"]).split()]
                chs += [{"clauses": [], "heading": cap or "Table (OCR)", "page": p0, "page_end": p1,
                         "body": part, "kind": "table"} for part, p0, p1 in split_tokens(toks, max_words, overlap)]
            chs.sort(key=lambda c: (c["page"], c["kind"] == "table"))
            for i, c in enumerate(chs):
                cl = clause_label(c["clauses"])
                head = f"{code} - {TITLES[code]}"
                ctx = " | ".join(x for x in (c["heading"], f"cl. {cl}" if cl else "", f"p. {c['page']}") if x)
                rec = {"id": f"{code}#{i}", "code": code, "title": TITLES[code], "kind": c["kind"],
                       "clauses": c["clauses"], "heading": c["heading"], "page": c["page"],
                       "page_end": c["page_end"], "text": c["body"],
                       "embed_text": f"{head} | {ctx}\n{c['body']}"}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
            print(f"{code:16} chunks={len(chs)}")
    print(f"wrote {n} chunks -> {out_path}")


if __name__ == "__main__":
    main()
