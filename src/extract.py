"""Step 1 - extract clean per-page text (and tables) from the IRC PDFs.

Output: data/processed/pages.jsonl  (one record per page / table)
  {"code","page","kind": "text"|"table","text"}

IRC:38-1988 has no text layer, so its text comes from the OCR output in data/ocr/.
Run:  python -m src.extract
"""
import json
import os
import re
import sys
import unicodedata

import pymupdf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR = os.path.join(ROOT, "data", "pdfs")
OCR_DIR = os.path.join(ROOT, "data", "ocr")
OUT = os.path.join(ROOT, "data", "processed", "pages.jsonl")

# Identified from each book's own title page (not from the file name:
# the file called "131.2022" is really IRC:73-2023).
BOOKS = {
    "irc.gov.in.067.2012.pdf":    {"code": "IRC:67-2012",    "title": "Code of Practice for Road Signs"},
    "irc.gov.in.035.2015.pdf":    {"code": "IRC:35-2015",    "title": "Code of Practice for Road Markings"},
    "irc.gov.in.sp.088.2010.pdf": {"code": "IRC:SP:88-2010", "title": "Manual on Road Safety Audit"},
    "irc.gov.in.sp.084.2014.pdf": {"code": "IRC:SP:84-2014", "title": "Manual of Specifications & Standards for Four Laning of Highways through PPP"},
    "irc.gov.in.131.2022.pdf":    {"code": "IRC:73-2023",    "title": "Geometric Design Standards for Non-Urban Roads"},
    "irc.gov.in.sp.023.1993.pdf": {"code": "IRC:SP:23-1993", "title": "Vertical Curves for Highways"},
    "irc.gov.in.038.1988.pdf":    {"code": "IRC:38-1988",    "title": "Design of Horizontal Curves for Highways and Design Tables", "ocr": True},
}

NUMERIC_PAGE_MAX_ALPHA = 0.30   # OCR pages with fewer letters than this (share of letters+digits) are number tables

HEADER_RE = re.compile(r"^\s*IRC\s*:?\s*(SP\s*:?\s*)?\d{1,3}\s*[-:]?\s*\d{4}\s*$", re.I)
PAGENO_RE = re.compile(r"^\s*[\dIVXivx]{1,4}\s*$")
# "1 4.1 1 .9" -> "14.11.9": clause numbers whose digits were split by spaces
SPLIT_CLAUSE_RE = re.compile(r"^(\d(?: ?\d)?(?: ?\. ?\d(?: ?\d)?){1,4})(?=\s+[A-Z]|\s*$)")


def clean_text(raw: str) -> str:
    t = unicodedata.normalize("NFKC", raw)
    # replacement characters: quote marks around a symbol ("�C�") or lost bullets
    t = re.sub(r"�(\w{1,3})�", r"'\1'", t)
    t = t.replace("�", " ")
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in t.splitlines()]
    lines = [l for l in lines if l]
    # drop running headers and bare page numbers near the top / bottom of the page
    keep = []
    for i, l in enumerate(lines):
        edge = i < 3 or i >= len(lines) - 3
        if HEADER_RE.match(l) or (edge and PAGENO_RE.match(l)):
            continue
        keep.append(l)
    fixed = []
    for l in keep:
        m = SPLIT_CLAUSE_RE.match(l)
        if m and " " in m.group(1):
            l = m.group(1).replace(" ", "") + l[m.end(1):]
        fixed.append(l)
    return "\n".join(fixed)


def table_to_markdown(rows):
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    # ignore "tables" that are really just text blocks / figures
    filled = sum(1 for r in rows for c in r if c)
    if filled < 0.5 * len(rows) * width:
        return None
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def extract_native(path, code):
    doc = pymupdf.open(path)
    for i, page in enumerate(doc):
        pno = i + 1
        tables, boxes = [], []
        try:
            for tb in page.find_tables().tables:
                md = table_to_markdown(tb.extract())
                if md:
                    tables.append(md)
                    boxes.append(pymupdf.Rect(tb.bbox))
        except Exception:
            pass
        if boxes:
            blocks = page.get_text("blocks", sort=True)
            parts = []
            for b in blocks:
                if b[6] != 0:  # image block
                    continue
                c = pymupdf.Point((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                if any(c in r for r in boxes):
                    continue
                parts.append(b[4])
            raw = "\n".join(parts)
        else:
            raw = page.get_text("text", sort=True)
        text = clean_text(raw)
        if len(text) >= 40:
            yield {"code": code, "page": pno, "kind": "text", "text": text}
        for md in tables:
            yield {"code": code, "page": pno, "kind": "table", "text": md}


def extract_ocr(code):
    path = os.path.join(OCR_DIR, "irc.gov.in.038.1988.jsonl")
    if not os.path.exists(path):
        print(f"  [skip] {code}: no OCR output at {path}")
        return
    seen, skipped = set(), []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["page"] in seen:
                continue
            seen.add(r["page"])
            letters = sum(c.isalpha() for c in r["text"])
            digits = sum(c.isdigit() for c in r["text"])
            if digits and letters / (letters + digits) < NUMERIC_PAGE_MAX_ALPHA:
                skipped.append(r["page"])       # numeric design tables: OCR digits are unreliable, so not indexed
                continue
            text = clean_text(r["text"])
            if len(text) >= 40:
                yield {"code": code, "page": r["page"], "kind": "text", "text": text, "ocr_conf": r.get("conf")}
    with open(os.path.join(os.path.dirname(OUT), "skipped_numeric_pages.json"), "w") as f:
        json.dump({code: sorted(skipped)}, f)
    print(f"  {code}: {len(skipped)} numeric-table pages not indexed (OCR digits unreliable)")


TABLE_CAP_RE = re.compile(r"^\s*table\s+[A-Za-z]?\d+[\w.\-]*", re.I | re.M)


def ocr_tables_pass(dpi=200):
    """Some tables are embedded as images (e.g. IRC:73 Table 4.3), so the text layer has the
    caption but not the numbers. OCR just those pages and store them as kind 'ocr_page'.
    Run:  python -m src.extract --ocr-tables
    """
    import numpy as np
    from rapidocr_onnxruntime import RapidOCR

    recs = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    recs = [r for r in recs if r["kind"] != "ocr_page"]
    digits = {}
    for r in recs:
        if r["kind"] == "table":
            k = (r["code"], r["page"])
            digits[k] = digits.get(k, 0) + len(re.findall(r"\d+(?:\.\d+)?", r["text"]))
    ocr = RapidOCR()
    new = []
    for fname, meta in BOOKS.items():
        if meta.get("ocr"):
            continue
        doc = pymupdf.open(os.path.join(PDF_DIR, fname))
        for i, page in enumerate(doc):
            if i <= 12 or not TABLE_CAP_RE.search(page.get_text("text")):
                continue                         # skip front matter / list of tables
            if digits.get((meta["code"], i + 1), 0) >= 6:
                continue                         # table numbers already captured
            pix = page.get_pixmap(dpi=dpi)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
            res, _ = ocr(img)
            res = res or []
            text = clean_text("\n".join(r[1] for r in res))
            conf = sum(float(r[2]) for r in res) / max(len(res), 1)
            new.append({"code": meta["code"], "page": i + 1, "kind": "ocr_page", "text": text, "ocr_conf": round(conf, 3)})
            print(f"  OCR {meta['code']} p{i+1}: {len(res)} lines, conf {conf:.2f}", flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in recs + new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"added {len(new)} OCR'd table pages")


def refresh_only(codes):
    """Re-extract only the given book codes and keep every other record (fast: e.g. IRC:38 after OCR)."""
    keep = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    keep = [r for r in keep if r["code"] not in codes]
    with open(OUT, "w", encoding="utf-8") as out:
        for r in keep:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
        for fname, meta in BOOKS.items():
            if meta["code"] not in codes:
                continue
            gen = extract_ocr(meta["code"]) if meta.get("ocr") else extract_native(os.path.join(PDF_DIR, fname), meta["code"])
            n = 0
            for rec in gen:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
            print(f"{meta['code']}: {n} records refreshed")


def main():
    if "--ocr-tables" in sys.argv:
        return ocr_tables_pass()
    if "--only" in sys.argv:
        return refresh_only(set(sys.argv[sys.argv.index("--only") + 1:]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    counts = {}
    with open(OUT, "w", encoding="utf-8") as out:
        for fname, meta in BOOKS.items():
            code = meta["code"]
            if meta.get("ocr"):
                gen = extract_ocr(code)
            else:
                gen = extract_native(os.path.join(PDF_DIR, fname), code)
            n_t = n_tab = 0
            for rec in gen:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec["kind"] == "table":
                    n_tab += 1
                else:
                    n_t += 1
            counts[code] = (n_t, n_tab)
            print(f"{code:16} text pages={n_t:4}  tables={n_tab:4}")
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
