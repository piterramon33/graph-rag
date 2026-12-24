"""Streamlit UI: ask a question, compare graph RAG with plain RAG, see the subgraph behind the answer.

Run: streamlit run src/graphrag_qa/app.py
Without ANTHROPIC_API_KEY it runs in offline mode (retrieval, evidence and subgraph, no generated answer).
"""

from __future__ import annotations

import os

import streamlit as st

from graphrag_qa.answer import answer, offline_answer
from graphrag_qa.config import MODEL
from graphrag_qa.evaluate import load_golden
from graphrag_qa.index import Index
from graphrag_qa.llm import AnthropicLLM, Budget, BudgetExceeded, LLMError
from graphrag_qa.retrieval import baseline, graph_search
from graphrag_qa.viz import to_dot, to_text

st.set_page_config(page_title="GraphRAG QA", layout="wide")


@st.cache_resource
def get_index() -> Index:
    return Index.load()


@st.cache_resource
def get_llm(cap: float):
    return AnthropicLLM(Budget(cap_usd=cap), model=MODEL)


index = get_index()
has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Graph mode", ["auto", "local", "global"], help="auto routes corpus-wide questions to global")
    compare = st.checkbox("Also run plain RAG baseline", value=True)
    live = st.checkbox(f"Generate answers with {MODEL}", value=has_key, disabled=not has_key)
    cap = st.number_input("Session spending cap (USD)", 0.0, 5.0, 0.50, 0.05)
    g = index.graph
    st.caption(f"{len(index.chunks)} chunks · {g.number_of_nodes()} entities · {g.number_of_edges()} relations · {len(index.communities)} communities")

st.title("GraphRAG question answering")
examples = [q["question"] for q in load_golden()]
picked = st.selectbox("Example questions from the golden set", [""] + examples)
question = st.text_input("Question", value=picked)

if question:
    rets = {"Graph RAG": graph_search(index, question, mode)}
    if compare:
        rets["Plain RAG"] = baseline(index, question)
    cols = st.columns(len(rets))
    for col, (label, ret) in zip(cols, rets.items()):
        with col:
            st.subheader(f"{label} · {ret.mode}")
            try:
                ans = answer(get_llm(cap), question, ret, purpose=f"ui:{label}") if live else offline_answer(ret)
            except (BudgetExceeded, LLMError) as exc:
                st.error(str(exc))
                ans = offline_answer(ret)
            st.markdown(ans.text)
            if ans.record:
                r = ans.record
                st.caption(f"{r.input_tokens} in / {r.output_tokens} out tokens · ${r.cost_usd:.4f} · {r.latency_s:.1f}s" + (" · cached" if r.cached else ""))
            if ans.invalid_citations:
                st.warning(f"Cited ids not in context: {ans.invalid_citations}")
            if ret.system == "graph":
                st.markdown("**Subgraph behind the answer**")
                st.graphviz_chart(to_dot(index, ret), use_container_width=True)
                with st.expander("Relations as text"):
                    st.code(to_text(index, ret, max_edges=80))
            with st.expander(f"Context sent to the model ({len(ret.context)} chars)"):
                st.text(ret.context)
