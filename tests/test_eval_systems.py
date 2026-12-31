"""full_eval can run a subset of systems, and rejects names it does not know."""

import pytest

from graphrag_qa.evaluate import full_eval

GOLDEN = [
    {
        "id": "T1",
        "category": "relationship",
        "question": "Which side effect do Alphazol and Betamab share?",
        "reference_answer": "Hepatotoxicity.",
        "facts": [["hepatotoxicity"]],
        "supporting_docs": ["drug-alpha", "drug-beta"],
    }
]


def test_full_eval_runs_only_the_named_systems(tiny_index, fake_llm):
    index, _ = tiny_index
    res = full_eval(fake_llm, index, GOLDEN, dense=False, systems=["graph", "baseline@k16"], log=lambda _: None)
    assert sorted(r["system"] for r in res["rows"]) == ["baseline@k16", "graph"]
    assert set(res["p50_latency_s"]) == {"baseline@k16", "graph"}


def test_full_eval_rejects_an_unknown_system(tiny_index, fake_llm):
    index, _ = tiny_index
    with pytest.raises(ValueError, match="unknown systems"):
        full_eval(fake_llm, index, GOLDEN, dense=False, systems=["graph", "baseline@k32"], log=lambda _: None)
