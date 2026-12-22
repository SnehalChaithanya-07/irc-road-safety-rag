# data/

This folder is empty in the GitHub repository on purpose. The IRC code books are copyrighted, and the text,
OCR output, chunks and search index built from them are derived from the books, so none of it is published.

| Folder | What goes there | In the repo? |
|---|---|---|
| `pdfs/` | The 7 IRC PDFs (names below) | No |
| `ocr/` | `irc.gov.in.038.1988.jsonl` - OCR of the scanned IRC:38 (made with `kaggle/ocr_irc38.ipynb`) | No |
| `processed/` | Extracted pages and chunks | No (rebuilt by `src.extract` / `src.chunk`) |
| `index/` | ChromaDB vector index and the embedding-model cache | No (rebuilt by `src.index`) |
| `sample/` | `SAMPLE_synthetic_audit.csv` - invented demo data | Yes |

## Books expected in `pdfs/`

| File name | Book |
|---|---|
| `irc.gov.in.067.2012.pdf` | IRC:67-2012 Code of Practice for Road Signs |
| `irc.gov.in.035.2015.pdf` | IRC:35-2015 Code of Practice for Road Markings |
| `irc.gov.in.sp.088.2010.pdf` | IRC:SP:88-2010 Manual on Road Safety Audit |
| `irc.gov.in.sp.084.2014.pdf` | IRC:SP:84-2014 Four Laning of Highways through PPP |
| `irc.gov.in.131.2022.pdf` | IRC:73-2023 Geometric Design Standards for Non-Urban Roads (the file's name says 131.2022; its title page says IRC:73-2023) |
| `irc.gov.in.sp.023.1993.pdf` | IRC:SP:23-1993 Vertical Curves for Highways |
| `irc.gov.in.038.1988.pdf` | IRC:38-1988 Design of Horizontal Curves (a scan: no text layer) |

These came from the public archive at https://law.resource.org/pub/in/bis/irc/ . Obtain them yourself, check that you
are allowed to use them, and prefer the current IRC edition for real work.
