"""Streamlit UI.  Run:  streamlit run app.py   (or double-click run.bat)"""
import io
import os

import pandas as pd
import streamlit as st

from src import config
from src.answer import answer
from src.compliance import load_audit, run_checks
from src.extract import BOOKS
from src.retrieve import Retriever, cite

st.set_page_config(page_title="IRC Road Safety Knowledge Assistant", layout="wide")
CFG = config.load()
SAMPLE = os.path.join(config.ROOT, "data", "sample", "SAMPLE_synthetic_audit.csv")


@st.cache_resource(show_spinner="Loading index...")
def get_retriever(size):
    return Retriever(size)


try:
    R = get_retriever(CFG["chunking"]["max_words"])
except Exception as e:
    st.error(f"Index not found ({e}). Build it first:  python -m src.chunk  then  python -m src.index")
    st.stop()

st.title("IRC Road Safety Knowledge Assistant")
st.caption("Searches the IRC code books (signs, markings, audit manual, geometric design, curves). "
           + ("A small local model (Ollama) writes a short answer from the retrieved clauses - always check it against the clauses below. "
              if CFG["answer"]["provider"] != "none" else "Retrieval-only: it shows the exact clauses without writing an answer. ") +
           "Page numbers are PDF page numbers, not the printed ones.")

with st.sidebar:
    st.header("Books indexed")
    counts = pd.Series([c["code"] for c in R.chunks]).value_counts()
    for meta in BOOKS.values():
        st.write(f"**{meta['code']}** - {meta['title']}  \n{counts.get(meta['code'], 0)} chunks")
    st.divider()
    st.write(f"Search: `{CFG['retrieval']['mode']}`, chunk size {CFG['chunking']['max_words']} words")

tab1, tab2 = st.tabs(["Ask the codes", "Compliance check"])

with tab1:
    q = st.text_input("Question", placeholder="e.g. What is the minimum width of a depressed median?")
    c1, c2 = st.columns(2)
    book = c1.selectbox("Limit to one book", ["All books"] + [m["code"] for m in BOOKS.values()])
    k = c2.slider("Results", 1, 10, CFG["retrieval"]["top_k"])
    if q:
        res = R.search(q, k=k, code=None if book == "All books" else book)
        if not res["answerable"]:
            st.warning(f"The books may not cover this (best match similarity {res['best_vector_sim']:.2f} is below the "
                       f"{CFG['retrieval']['min_vector_score']:.2f} cut-off). Results below are the closest text, not necessarily an answer.")
        try:
            written = answer(q, res["hits"], CFG)
            if written:
                st.info(written)
        except Exception as e:
            st.error(f"Answer step failed: {e}")
        for i, h in enumerate(res["hits"], 1):
            with st.expander(f"{i}. {cite(h)}  -  {h['heading'][:80]}", expanded=i == 1):
                st.markdown(h["text"] if h["kind"] == "table" else h["text"].replace("\n", "  \n"))
                st.caption(f"{h['title']} | similarity {h['vector_sim']:.2f}" if h["vector_sim"] is not None else h["title"])

with tab2:
    st.write("Upload the CSV or Excel file exported by the road-safety audit pipeline. The checker compares the measurements "
             "with the thresholds in `config.yaml` and shows the IRC clauses that govern each rule as evidence.")
    up = st.file_uploader("Audit file (CSV or Excel)", type=["csv", "xlsx"])
    use_sample = st.button("Use the SYNTHETIC sample file")
    src, name = (up, up.name) if up else ((SAMPLE, os.path.basename(SAMPLE)) if use_sample else (None, None))
    if src is not None:
        if "synthetic" in name.lower() or "sample" in name.lower():
            st.warning("This is SYNTHETIC demo data - the numbers are invented. Do not treat the result as a real audit.")
        try:
            df = load_audit(src)
            res = run_checks(df, get_retriever(CFG["compliance"]["evidence_chunk_words"]))
        except Exception as e:
            st.error(f"Could not process this file: {e}")
            st.stop()
        s = res["summary"]
        st.write(f"{s['frames']} rows, spanning about {s['duration_s']:.0f} s of video "
                 "(newer exports have one row per sign, so several rows can share a timestamp).")
        icon = {"PASS": "PASS", "FAIL": "FAIL", "INFO": "INFO", "NO DATA": "NO DATA"}
        st.dataframe(pd.DataFrame([{"Rule": f["title"], "Result": icon[f["status"]], "Measured": f["measured"],
                                    "Threshold used": f["rule"]} for f in res["findings"]]),
                     hide_index=True, width="stretch")
        for f in res["findings"]:
            with st.expander(f"{f['status']} - {f['title']}"):
                st.write(f"**Measured:** {f['measured']}")
                if f["rule"]:
                    st.write(f"**Rule applied:** {f['rule']}")
                if f["threshold_found_in_evidence"] is not None:
                    st.write("**Threshold appears in the cited clause text:** " +
                             ("yes" if f["threshold_found_in_evidence"] else "NO - check the clauses before trusting this result"))
                if f["note"]:
                    st.caption(f["note"])
                if f["values_in_evidence"]:
                    st.write("Values with units found in the evidence: " + ", ".join(f["values_in_evidence"]))
                for e in f["evidence"]:
                    st.markdown(f"**{e['cite']}** - {e['heading'][:80]}")
                    st.text(e["text"][:700])
