# Retrieval evaluation

28 answerable questions + 6 questions the books cannot answer. A chunk is relevant when it comes from a gold
book and contains the gold text (`eval/questions.jsonl`). Hit@k = share of questions with a relevant chunk in the top k.

| chunk size | search | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|---|---|
| 150 words | vector | 0.61 | 0.82 | 0.86 | 0.89 | 0.72 |
| 150 words | bm25 | 0.71 | 0.86 | 0.86 | 1.00 | 0.80 |
| 150 words | hybrid | 0.71 | 0.96 | 0.96 | 1.00 | 0.83 |
| 300 words | vector | 0.57 | 0.75 | 0.89 | 0.89 | 0.68 |
| 300 words | bm25 | 0.68 | 0.89 | 0.89 | 0.96 | 0.78 |
| 300 words | hybrid | 0.68 | 0.89 | 0.93 | 0.96 | 0.80 |
| 500 words | vector | 0.39 | 0.64 | 0.71 | 0.82 | 0.53 |
| 500 words | bm25 | 0.64 | 0.79 | 0.86 | 0.93 | 0.73 |
| 500 words | hybrid | 0.46 | 0.79 | 0.89 | 1.00 | 0.65 |

## 'Not found' threshold

Best vector-similarity cut-off on this set: **0.64** (accuracy 0.97).
Lowest similarity among answerable questions: 0.66; highest among unanswerable: 0.69.
If those two ranges overlap, no single threshold separates them - treat 'not found' as a hint, not a guarantee.

## Misses

- w150/vector: q16, q17, q27
- w300/vector: q07, q16, q17
- w300/bm25: q23
- w300/hybrid: q23
- w500/vector: q07, q10, q14, q16, q18
- w500/bm25: q16, q23

_Small hand-written set: use it to compare settings, not as an absolute accuracy figure._
