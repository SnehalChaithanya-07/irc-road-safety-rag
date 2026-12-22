"""Step 6 - retrieval evaluation.

For every answerable question a chunk counts as RELEVANT if it comes from a gold book and its text
contains every string in "must" (so the test does not depend on how the text happened to be chunked).
Reports Hit@1/3/5/10 and MRR for chunk sizes x search modes, and calibrates the "not found" threshold
with the questions that the books cannot answer.

Run:  python -m eval.run_eval            (builds missing chunk sizes / indexes itself)
      python -m eval.run_eval --quick    (chunk size from config.yaml only)
Writes eval/results.md and eval/results.json
"""
import json
import os
import re
import sys
import time

from src import chunk, config, index
from src.retrieve import Retriever

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = [150, 300, 500]
MODES = ["vector", "bm25", "hybrid"]
KS = [1, 3, 5, 10]


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def load_questions():
    with open(os.path.join(HERE, "questions.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def is_relevant(c, q):
    return c["code"] in q["codes"] and all(norm(m) in norm(c["text"]) for m in q["must"])


def ensure_built(size):
    if not os.path.exists(config.chunks_path(size)):
        chunk.main(size)
    try:
        index.get_client().get_collection(index.collection_name(size))
    except Exception:
        index.build(size)


def check_gold(chunks, questions):
    bad = []
    for q in questions:
        if q["codes"] and not any(is_relevant(c, q) for c in chunks):
            bad.append(q["id"])
    return bad


def evaluate(r, questions, mode):
    ans = [q for q in questions if q["codes"]]
    hits_at = {k: 0 for k in KS}
    rr, misses = 0.0, []
    for q in ans:
        res = r.search(q["q"], k=max(KS), mode=mode)["hits"]
        rank = next((i + 1 for i, h in enumerate(res) if is_relevant(h, q)), None)
        if rank:
            rr += 1.0 / rank
            for k in KS:
                hits_at[k] += rank <= k
        else:
            misses.append(q["id"])
    n = len(ans)
    return {"n": n, **{f"hit@{k}": hits_at[k] / n for k in KS}, "mrr": rr / n, "misses": misses}


def calibrate(r, questions):
    sims = [(q["codes"] != [], r.search(q["q"], k=1)["best_vector_sim"]) for q in questions]
    best = None
    for t in [x / 100 for x in range(30, 90, 2)]:
        acc = sum((s >= t) == is_ans for is_ans, s in sims) / len(sims)
        if best is None or acc > best[1] + 1e-9:
            best = (t, acc)
    ans_s = sorted(s for a, s in sims if a)
    un_s = sorted(s for a, s in sims if not a)
    return {"best_threshold": best[0], "accuracy": best[1],
            "answerable_sim_min": ans_s[0] if ans_s else None, "unanswerable_sim_max": un_s[-1] if un_s else None}


def main():
    quick = "--quick" in sys.argv
    cfg = config.load()
    sizes = [cfg["chunking"]["max_words"]] if quick else SIZES
    questions = load_questions()
    results = {}
    for size in sizes:
        ensure_built(size)
        r = Retriever(size)
        bad = check_gold(r.chunks, questions)
        if bad:
            print(f"[w{size}] WARNING: no chunk contains the gold text for {bad} - fix the question or the text")
        for mode in MODES:
            t = time.time()
            results[f"w{size}/{mode}"] = evaluate(r, questions, mode)
            print(f"w{size:<4} {mode:7} " + "  ".join(f"hit@{k}={results[f'w{size}/{mode}'][f'hit@{k}']:.2f}" for k in KS)
                  + f"  mrr={results[f'w{size}/{mode}']['mrr']:.2f}  ({time.time()-t:.0f}s)")
        if size == cfg["chunking"]["max_words"]:
            cal = calibrate(r, questions)
            results["calibration"] = cal
            print("calibration:", cal)
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    write_md(results, questions)


def write_md(results, questions):
    n = sum(1 for q in questions if q["codes"])
    u = len(questions) - n
    L = ["# Retrieval evaluation", "",
         f"{n} answerable questions + {u} questions the books cannot answer. A chunk is relevant when it comes from a gold",
         "book and contains the gold text (`eval/questions.jsonl`). Hit@k = share of questions with a relevant chunk in the top k.", "",
         "| chunk size | search | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |", "|---|---|---|---|---|---|---|"]
    for key, v in results.items():
        if key == "calibration":
            continue
        size, mode = key.split("/")
        L.append(f"| {size[1:]} words | {mode} | " + " | ".join(f"{v[f'hit@{k}']:.2f}" for k in KS) + f" | {v['mrr']:.2f} |")
    cal = results.get("calibration")
    if cal:
        L += ["", "## 'Not found' threshold", "",
              f"Best vector-similarity cut-off on this set: **{cal['best_threshold']:.2f}** (accuracy {cal['accuracy']:.2f}).",
              f"Lowest similarity among answerable questions: {cal['answerable_sim_min']:.2f}; "
              f"highest among unanswerable: {cal['unanswerable_sim_max']:.2f}.",
              "If those two ranges overlap, no single threshold separates them - treat 'not found' as a hint, not a guarantee."]
    L += ["", "## Misses", ""]
    for key, v in results.items():
        if key != "calibration" and v["misses"]:
            L.append(f"- {key}: {', '.join(v['misses'])}")
    L += ["", "_Small hand-written set: use it to compare settings, not as an absolute accuracy figure._"]
    with open(os.path.join(HERE, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote eval/results.md")


if __name__ == "__main__":
    main()
