import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")
INDEX_DIR = os.path.join(ROOT, "data", "index")


def load(path=None):
    path = path or os.path.join(ROOT, "config.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def chunks_path(max_words):
    return os.path.join(PROCESSED, f"chunks_w{max_words}.jsonl")
