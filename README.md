# IRC Road Safety Knowledge Assistant (RAG)

A local retrieval-augmented question-answering (RAG) system over Indian Roads Congress (IRC) road-safety code books:
signs (IRC:67), markings (IRC:35), audit manual (IRC:SP:88), highway standards (IRC:SP:84, IRC:73),
vertical curves (IRC:SP:23) and horizontal curves (IRC:38). Built during an AI-assisted road-safety-audit internship.

**The IRC books are not included in this repository** (copyright). To run it you add the PDFs yourself and rebuild the
index - see "Setup from a fresh clone" below and `data/README.md`.

Everything lives in this folder and runs from its own `.venv`.

## Setup from a fresh clone
1. Python 3.11+ (developed on 3.12), then: `python -m venv .venv` and `.venv\Scripts\pip install -r requirements.txt`
2. Put the 7 PDFs in `data/pdfs/` (names in `data/README.md`). IRC:38 is a scan: OCR it with `kaggle/ocr_irc38.ipynb`
   and save the result as `data/ocr/irc.gov.in.038.1988.jsonl` (or skip it - the rest still works if you remove it from `BOOKS` in `src/extract.py`).
3. Build: `python -m src.extract`, `python -m src.extract --ocr-tables`, `python -m src.chunk`, `python -m src.index`
   (the extract step is slow, about 30 minutes).
4. For written answers install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b`, and keep `answer.provider: langchain`
   in `config.yaml`. For search only, set `answer.provider: none`.
5. Start the app with `run.bat`, or `.venv\Scripts\python -m streamlit run app.py`.

## What it does
1. **Ask the codes** - type a question, get the closest clauses with book, clause number and page.
   A small local model (Ollama, `qwen2.5:3b`, free, no API key) writes a short answer from the top clauses, quoting
   numbers and citing excerpts like [2]; the clauses are always shown underneath so you can verify. The answer step is a
   LangChain chain (`src/lc.py`); the search itself is this project's own code, not LangChain's. Set
   `answer.provider: none` in `config.yaml` for retrieval-only. Needs the Ollama app running and `ollama pull qwen2.5:3b`.
2. **Compliance check** - load the CSV/Excel file written by the internship's computer-vision road-audit pipeline (not included in this repository;
   a synthetic sample is in `data/sample/`).
   Lane width, sign height and curve radius are compared with the thresholds in `config.yaml`, and the IRC clauses
   that govern each rule are shown as evidence, with a text check that the threshold really appears in them.
   No language model is involved in the pass/fail decision.

## Run it
```
run.bat                              (or:  .venv\Scripts\python -m streamlit run app.py)
```
Rebuild from scratch (only needed if you change the PDFs or `config.yaml`):
```
.venv\Scripts\python -m src.extract              # text + tables from the PDFs   (slow: ~30 min, table detection)
.venv\Scripts\python -m src.extract --ocr-tables # OCR the pages whose tables are images (~5 min)
.venv\Scripts\python -m src.extract --only IRC:38-1988   # refresh IRC:38 after new OCR output
.venv\Scripts\python -m src.chunk                # clause-aware chunks
.venv\Scripts\python -m src.index                # embeddings -> ChromaDB
.venv\Scripts\python -m eval.run_eval            # evaluation (writes eval/results.md)
.venv\Scripts\python -m src.compliance data\sample\SAMPLE_synthetic_audit.csv
```
New machine: `python -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`
(the embedding model, ~130 MB, downloads on first index build into `data/index/models`).

## Layout
```
app.py              Streamlit UI (two tabs)
config.yaml         chunk size, search mode, thresholds (edit here)
src/extract.py      PDF -> clean pages + tables (+ OCR for image-only parts)
src/chunk.py        clause-aware chunking with per-chunk page numbers
src/index.py        fastembed (bge-small) + ChromaDB
src/retrieve.py     vector + BM25 hybrid search (reciprocal-rank fusion)
src/compliance.py   audit CSV vs IRC clauses
src/lc.py           LangChain layer: BaseRetriever wrapper + prompt | ChatOllama | parser chain (LCEL)
src/answer.py       written answers: langchain (default), plain Ollama call, or none
src/make_sample_csv.py   SYNTHETIC demo CSV
eval/               questions.jsonl, run_eval.py, results.md
kaggle/             notebook to OCR IRC:38 on Kaggle instead of the laptop
data/pdfs, data/ocr, data/processed, data/index, data/sample
```

## Things you should know
- **Book identities:** the PDF named `irc.gov.in.131.2022.pdf` is actually **IRC:73-2023** (checked on its title page).
- **IRC:38-1988 is a scan** with no text layer; its text comes from OCR (`data/ocr`, done on Kaggle). Only about 110 of
  its 417 pages are narrative guidelines. The other ~300 pages are long numeric design tables whose OCR digits are
  unreliable, so they are **not indexed** (list in `data/processed/skipped_numeric_pages.json`). Use the original
  book for those table values.
- **Text-layer glitches:** the books' own text layers sometimes split a number (e.g. "1 00 mm" for 100 mm, found in
  IRC:SP:84 p.118). Search still finds the clause, but verify numbers against the page.
- **Some tables are pictures** (e.g. IRC:73 Table 4.3 lane widths). Those pages are OCR'd by `--ocr-tables`; the text
  is marked `[OCR of table page]`. Spacing in OCR text can be poor.
- **Page numbers are PDF page numbers**, not the printed ones.
- **Editions:** these are the editions found on the public archive; newer revisions of some codes may exist.
  Check against the current IRC edition before using any threshold in real work.
- **The sample CSV is synthetic.** Only a real pipeline export gives a real audit.
- Pipeline thresholds in `config.yaml` were copied by hand from the (separate, not included) audit pipeline's `combined_code.py` / `app.py`
  (sign height 2.0 m, design speed 80 km/h, lane width 3.5 m, curve radius 400 m). Keep them in sync.
- The IRC books are copyrighted and are not part of this repository. Do not commit anything from `data/` other than
  the placeholder files and the synthetic sample (`.gitignore` already blocks it).
- `eval/answer_results*.md/json` and `eval/results.*` quote short passages from the books as evidence of what the system returned.

## Evaluation
28 hand-written questions with known answers + 6 the books cannot answer (`eval/questions.jsonl`; a chunk counts as
relevant if it is from the gold book and contains the gold text). Full table in `eval/results.md`. Headline:

| chunk size | search | Hit@1 | Hit@3 | Hit@10 | MRR |
|---|---|---|---|---|---|
| **150 words** | **hybrid** | 0.71 | 0.96 | 1.00 | 0.83 |
| 300 words | hybrid | 0.68 | 0.89 | 0.96 | 0.80 |
| 500 words | hybrid | 0.46 | 0.79 | 1.00 | 0.65 |

Hybrid (vector + keyword) beat either alone at every size, so the default is 150-word chunks with hybrid search. The
compliance checker uses 300-word chunks for evidence because 150 words sometimes cuts off the sentence that holds the number.
The "not found" cut-off (0.64) separates off-topic from answerable questions only partly (scores overlap), so the
warning is a hint. This is a small set made for comparing settings - not a general accuracy figure.
IRC:38 is covered by one question only (q28), so retrieval quality on it is barely tested.

### Written answers (`python -m eval.run_answer_eval`, output in `eval/answer_results.md`)
Same 34 questions, `qwen2.5:3b`, temperature 0, top 5 chunks, ~5 s per answer on an RTX 3050 (4 GB).
- Automatic checks: 25/28 answerable questions answered (3 refused: q01, q06, q07); 23/25 cited an excerpt;
  every number in all 25 answers appears in the excerpts; 6/6 off-topic questions correctly refused.
- My manual read against the gold text: about 23 of 28 gave the right fact, 1 gave a wrong one (q12 quoted 600 mm /
  2.1 m instead of the 300 mm kerb offset), 3 wrongly said "not found", and q28 was not verified. Some answers paste
  raw clause text (q13, q23) rather than summarising. This is one run on a small set, judged by one person
  (not independent), so treat it as a rough indication, not an accuracy figure. A 3B model can still misread a clause -
  check the clause shown under each answer.
- **LangChain run (current default, `provider: langchain`, `src/lc.py`):** same questions and settings; 25/28 answered,
  21/25 cited an excerpt, all numbers grounded, 6/6 off-topic refused, ~3.7 s per answer. 31 of 34 answers were
  identical to the plain-Ollama run above (kept in `eval/answer_results_plain_ollama.md`). Differences: q17 gave the
  right 40 m spacing but reversed the condition ("greater than 20 degrees"; the book says less than), q25 dropped a
  repeated citation, q16 was reworded. So LangChain did not change quality; small wording differences between runs
  are normal for a 3B model.