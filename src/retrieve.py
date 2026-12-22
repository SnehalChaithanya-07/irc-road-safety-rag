"""Step 4 - hybrid retrieval: vector (Chroma) + keyword (BM25), merged with reciprocal-rank fusion.

    r = Retriever(max_words=300)
    r.search("minimum width of a zebra crossing", k=5)
"""
import re

from rank_bm25 import BM25Okapi

from . import config, index

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.:\-/][a-z0-9]+)*")


def tokenize(s):
    return TOKEN_RE.findall(s.lower())


class Retriever:
    def __init__(self, max_words=None, cfg=None):
        self.cfg = cfg or config.load()
        self.max_words = max_words or self.cfg["chunking"]["max_words"]
        self.chunks = index.load_chunks(self.max_words)
        self.by_id = {c["id"]: c for c in self.chunks}
        self.ids = [c["id"] for c in self.chunks]
        self.bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in self.chunks])
        self.col = index.get_client().get_collection(index.collection_name(self.max_words))
        self.model = index.get_model(self.cfg["embeddings"]["model"])
        self.prefix = self.cfg["embeddings"]["query_prefix"]

    # --- the two retrievers -------------------------------------------------
    def vector(self, query, n, code=None):
        q = list(self.model.embed([self.prefix + query]))[0].tolist()
        res = self.col.query(query_embeddings=[q], n_results=n, where={"code": code} if code else None)
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]   # cosine similarity

    def keyword(self, query, n, code=None):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if code and self.chunks[i]["code"] != code:
                continue
            out.append((self.ids[i], float(scores[i])))
            if len(out) >= n:
                break
        return out

    # --- public search ------------------------------------------------------
    def search(self, query, k=None, mode=None, code=None):
        r = self.cfg["retrieval"]
        k, mode, n = k or r["top_k"], mode or r["mode"], r["candidates"]
        vec = self.vector(query, n, code)
        best_vec = vec[0][1] if vec else 0.0
        vec_score = dict(vec)
        if mode == "vector":
            ranked = [(i, s) for i, s in vec]
        elif mode == "bm25":
            ranked = self.keyword(query, n, code)
        else:  # hybrid: reciprocal rank fusion
            fused = {}
            for w, lst in ((r["vector_weight"], vec), (r["bm25_weight"], self.keyword(query, n, code))):
                for rank, (cid, _) in enumerate(lst):
                    fused[cid] = fused.get(cid, 0.0) + w / (r["rrf_k"] + rank + 1)
            ranked = sorted(fused.items(), key=lambda x: -x[1])
        hits = []
        for cid, score in ranked[:k]:
            c = dict(self.by_id[cid])
            c["score"] = score
            c["vector_sim"] = vec_score.get(cid)
            hits.append(c)
        return {"hits": hits, "best_vector_sim": best_vec,
                "answerable": best_vec >= r["min_vector_score"]}


def cite(c):
    cl = c["clauses"]
    clause = f", cl. {cl[0]}" if len(cl) == 1 else (f", cl. {cl[0]}-{cl[-1]}" if cl else "")
    pages = f"p. {c['page']}" if c["page"] == c["page_end"] else f"pp. {c['page']}-{c['page_end']}"
    return f"{c['code']}{clause} ({pages}, PDF page numbering)"
