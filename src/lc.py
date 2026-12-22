"""Thin LangChain layer over the project's own retriever and local model.

The search itself (clause-aware chunks, vector + BM25, reciprocal-rank fusion) is still src/retrieve.py.
LangChain provides: a BaseRetriever wrapper (-> Documents), a prompt template, ChatOllama and an LCEL chain:

    question -> IRCRetriever -> numbered excerpts -> prompt | ChatOllama | StrOutputParser

Same system prompt, same model and same settings as src/answer.py's direct Ollama call, so results are comparable.
"""
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_ollama import ChatOllama

from .retrieve import cite

SYSTEM = (
    "You answer questions about Indian road standards (IRC codes) using ONLY the numbered excerpts provided. "
    "Quote numbers exactly as written and cite the excerpt number like [2]. "
    "If the excerpts do not contain the answer, reply exactly: 'Not found in the provided IRC excerpts.' "
    "Never use outside knowledge."
)


def hit_to_doc(h):
    return Document(page_content=h["text"], metadata={
        "citation": cite(h), "code": h["code"], "title": h["title"], "clauses": h["clauses"],
        "page": h["page"], "page_end": h["page_end"], "kind": h["kind"], "vector_sim": h["vector_sim"]})


class IRCRetriever(BaseRetriever):
    """Wraps src.retrieve.Retriever so it can be used in any LangChain chain."""
    retriever: Any
    k: int = 5
    mode: Optional[str] = None
    code: Optional[str] = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        res = self.retriever.search(query, k=self.k, mode=self.mode, code=self.code)
        return [hit_to_doc(h) for h in res["hits"]]


def format_docs(docs):
    return "\n\n".join(f"[{i+1}] {d.metadata['citation']}\n{d.page_content}" for i, d in enumerate(docs))


def build_chain(cfg):
    """Return a chain: {'question', 'docs'} -> answer text."""
    a = cfg["answer"]
    llm = ChatOllama(model=a["ollama_model"], base_url=a.get("ollama_url", "http://localhost:11434"),
                     temperature=0, num_ctx=a.get("num_ctx", 4096), num_predict=350,
                     client_kwargs={"timeout": a.get("timeout_s", 300)})
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM),
        ("human", "Excerpts:\n{context}\n\nQuestion: {question}")])
    return (RunnablePassthrough.assign(context=RunnableLambda(lambda x: format_docs(x["docs"][: a["max_context_chunks"]])))
            | prompt | llm | StrOutputParser())


def answer_from_hits(question, hits, cfg):
    """Used by src/answer.py: answer from hits that were already retrieved (keeps the UI and eval identical)."""
    docs = [hit_to_doc(h) for h in hits]
    return build_chain(cfg).invoke({"question": question, "docs": docs}).strip()


def full_rag_chain(retriever, cfg, k=5, code=None):
    """The whole pipeline as one LangChain runnable: question string -> {'docs', 'answer'}."""
    r = IRCRetriever(retriever=retriever, k=k, code=code)
    chain = build_chain(cfg)
    return ({"question": RunnablePassthrough(), "docs": r}
            | RunnablePassthrough.assign(answer=chain))
