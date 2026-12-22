"""Written answers from the retrieved clauses, using a local model (no API key needed).

Providers (answer.provider in config.yaml):
  none       retrieval only, no written answer
  langchain  LangChain chain + local Ollama model (default, see src/lc.py)
  ollama     same model through a plain HTTP call
"""
from .retrieve import cite

SYSTEM = (
    "You answer questions about Indian road standards (IRC codes) using ONLY the numbered excerpts provided. "
    "Quote numbers exactly as written and cite the excerpt number like [2]. "
    "If the excerpts do not contain the answer, reply exactly: 'Not found in the provided IRC excerpts.' "
    "Never use outside knowledge."
)


NOT_FOUND = "Not found in the provided IRC excerpts."


def _context(hits, n):
    return "\n\n".join(f"[{i+1}] {cite(h)}\n{h['text']}" for i, h in enumerate(hits[:n]))


def _ollama(question, hits, a):
    """Local model through the Ollama server (free, runs on this PC). Uses only the standard library."""
    import json
    import urllib.request

    body = {
        "model": a["ollama_model"], "stream": False,
        "options": {"temperature": 0, "num_ctx": a.get("num_ctx", 4096), "num_predict": 350},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": f"Excerpts:\n{_context(hits, a['max_context_chunks'])}\n\nQuestion: {question}"}],
    }
    req = urllib.request.Request(a.get("ollama_url", "http://localhost:11434") + "/api/chat",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=a.get("timeout_s", 300)) as r:
            return json.loads(r.read())["message"]["content"].strip()
    except OSError as e:
        raise RuntimeError(f"Cannot reach Ollama at {a.get('ollama_url', 'http://localhost:11434')} "
                           f"(is the Ollama app running and the model pulled?): {e}")


def answer(question, hits, cfg):
    a = cfg["answer"]
    if a["provider"] == "none":
        return None
    if a["provider"] == "langchain":
        from .lc import answer_from_hits
        try:
            return answer_from_hits(question, hits, cfg)
        except Exception as e:  # connection refused / model missing
            raise RuntimeError(f"LangChain + Ollama call failed (is the Ollama app running and the model pulled?): {e}")
    if a["provider"] == "ollama":
        return _ollama(question, hits, a)
    raise ValueError(f"Unknown answer provider: {a['provider']}")
