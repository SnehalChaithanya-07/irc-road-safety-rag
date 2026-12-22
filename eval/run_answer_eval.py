"""Checks the written-answer step (local model). Run: python -m eval.run_answer_eval [--limit N]

For every eval question it retrieves the top chunks, asks the model, then measures:
  - cited      : answer cites a valid excerpt number like [2]
  - grounded   : every number in the answer also appears in the excerpts it was given
  - refused    : answer is the exact 'Not found' sentence
Answerable questions should NOT be refused; unanswerable ones (u01..) SHOULD be refused.
These are automatic proxies - correctness of the wording still needs a human read (see the .md output).
"""
import json
import os
import re
import sys
import time

from src.answer import NOT_FOUND, answer
from src.config import ROOT, load as load_config
from src.retrieve import Retriever, cite

NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers(text):
    return set(NUM.findall(text))


def judge(ans, hits, n):
    ctx = " ".join(cite(h) + " " + h["text"] for h in hits[:n])  # the model also sees the citation line
    refused = ans.strip().rstrip(".").lower() == NOT_FOUND.rstrip(".").lower()
    cites = [int(c) for c in re.findall(r"\[(\d+)\]", ans)]
    cited = bool(cites) and all(1 <= c <= n for c in cites)
    # ignore the [n] markers themselves and clause numbers quoted from the excerpt headers
    body = re.sub(r"\[\d+\]", " ", ans)
    ungrounded = sorted(x for x in numbers(body) if x not in numbers(ctx))
    return {"refused": refused, "cited": cited, "ungrounded_numbers": ungrounded}


def main(limit=None):
    cfg = load_config()
    n = cfg["answer"]["max_context_chunks"]
    R = Retriever(cfg["chunking"]["max_words"])
    qs = [json.loads(l) for l in open(os.path.join(ROOT, "eval", "questions.jsonl"), encoding="utf-8") if l.strip()]
    if limit:
        qs = qs[:limit]
    rows = []
    for q in qs:
        res = R.search(q["q"], k=cfg["retrieval"]["top_k"])
        t = time.time()
        ans = answer(q["q"], res["hits"], cfg)
        j = judge(ans, res["hits"], n)
        j.update(id=q["id"], q=q["q"], answer=ans, secs=round(time.time() - t, 1), unanswerable=q["id"].startswith("u"),
                 gate_says_answerable=res["answerable"])
        rows.append(j)
        print(f"{q['id']} {j['secs']}s refused={j['refused']} cited={j['cited']} ungrounded={j['ungrounded_numbers']}", flush=True)

    A = [r for r in rows if not r["unanswerable"]]
    U = [r for r in rows if r["unanswerable"]]
    pct = lambda x, d: f"{x}/{d} ({(100 * x / d) if d else 0:.0f}%)"
    lines = [f"# Written-answer check ({cfg['answer']['ollama_model']})", "",
             f"- Answerable questions answered (not refused): {pct(sum(not r['refused'] for r in A), len(A))}",
             f"- Of those, cited a valid excerpt: {pct(sum(r['cited'] for r in A if not r['refused']), sum(not r['refused'] for r in A))}",
             f"- Of those, every number found in the excerpts: {pct(sum(not r['ungrounded_numbers'] for r in A if not r['refused']), sum(not r['refused'] for r in A))}",
             f"- Unanswerable questions correctly refused: {pct(sum(r['refused'] for r in U), len(U))}",
             f"- Mean time per answer: {sum(r['secs'] for r in rows) / max(len(rows), 1):.1f} s", "",
             "Automatic proxies only: a grounded, cited answer can still be badly worded or pick the wrong excerpt. "
             "Read the answers below.", "", "## Answers", ""]
    for r in rows:
        lines += [f"**{r['id']}** {r['q']}  ", f"> {r['answer']}".replace("\n", "\n> "),
                  f"_refused={r['refused']} cited={r['cited']} ungrounded={r['ungrounded_numbers']}_", ""]
    out = os.path.join(ROOT, "eval", "answer_results.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    json.dump(rows, open(os.path.join(ROOT, "eval", "answer_results.json"), "w", encoding="utf-8"), indent=1)
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    main(lim)
