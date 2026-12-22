"""Step 3 - embed every chunk and store it in ChromaDB (persistent, inside this project).

Run:  python -m src.index [max_words]
"""
import json
import os
import sys
import time

import chromadb
import numpy as np
from fastembed import TextEmbedding

from . import config

MODEL_CACHE = os.path.join(config.INDEX_DIR, "models")
CHROMA_DIR = os.path.join(config.INDEX_DIR, "chroma")

_models = {}


def get_model(name):
    if name not in _models:
        _models[name] = TextEmbedding(model_name=name, cache_dir=MODEL_CACHE)
    return _models[name]


def collection_name(max_words):
    return f"irc_w{max_words}"


def get_client():
    return chromadb.PersistentClient(path=CHROMA_DIR)


def load_chunks(max_words):
    with open(config.chunks_path(max_words), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def build(max_words, cfg=None):
    cfg = cfg or config.load()
    chunks = load_chunks(max_words)
    model = get_model(cfg["embeddings"]["model"])
    t0 = time.time()
    vecs = np.array(list(model.embed([c["embed_text"] for c in chunks], batch_size=32)), dtype="float32")
    print(f"w{max_words}: embedded {len(chunks)} chunks in {time.time()-t0:.0f}s, dim={vecs.shape[1]}")
    client = get_client()
    name = collection_name(max_words)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    B = 500
    for i in range(0, len(chunks), B):
        part = chunks[i:i + B]
        col.add(
            ids=[c["id"] for c in part],
            embeddings=vecs[i:i + B].tolist(),
            documents=[c["text"] for c in part],
            metadatas=[{"code": c["code"], "kind": c["kind"], "page": c["page"], "page_end": c["page_end"],
                        "heading": c["heading"], "clauses": ",".join(c["clauses"])} for c in part],
        )
    print(f"w{max_words}: stored in Chroma collection '{name}' ({col.count()} items)")


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [config.load()["chunking"]["max_words"]]
    for s in sizes:
        build(s)
