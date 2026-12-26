"""The golden set is consistent with the corpus, and the committed index (if present) still scores."""

import json

import pytest

from graphrag_qa.config import CORPUS_DIR, INDEX_DIR, RESULTS_DIR
from graphrag_qa.evaluate import CATEGORIES, fact_found, load_golden, retrieval_eval
from graphrag_qa.retrieval import route

GOLDEN = load_golden()
CORPUS = {p.stem: p.read_text(encoding="utf-8").lower() for p in CORPUS_DIR.glob("*.md")}


def test_ids_and_categories():
    assert len({q["id"] for q in GOLDEN}) == len(GOLDEN)
    assert {q["category"] for q in GOLDEN} == set(CATEGORIES)


@pytest.mark.parametrize("q", GOLDEN, ids=lambda q: q["id"])
def test_facts_exist_in_corpus(q):
    for d in q["supporting_docs"]:
        assert d in CORPUS, d
    for fact in q["facts"]:
        for term in fact:
            assert any(alt.lower() in text for text in CORPUS.values() for alt in term.split("|")), term


@pytest.mark.parametrize("q", GOLDEN, ids=lambda q: q["id"])
def test_router_matches_category(q):
    assert route(q["question"]) == ("global" if q["category"] == "global" else "local")


def test_fact_found_needs_one_line():
    assert fact_found(["velorin", "brightwater"], "velorin is made by brightwater")
    assert not fact_found(["velorin", "brightwater"], "velorin\nbrightwater")
    assert fact_found(["liver|hepatotoxicity"], "causes hepatotoxicity")


@pytest.mark.skipif(not (INDEX_DIR / "graph.json").exists(), reason="no committed index")
def test_committed_index_retrieval_eval_runs():
    from graphrag_qa.index import Index

    res = retrieval_eval(Index.load(use_dense=False), GOLDEN, dense=False)
    assert set(res["summary"]) >= {"baseline@k8", "graph-auto"}
    ref = RESULTS_DIR / "retrieval_eval.json"
    if ref.exists():
        old = json.loads(ref.read_text(encoding="utf-8"))["summary"]
        for system in old:
            assert res["summary"][system]["all"]["fact_recall"] + 0.02 >= old[system]["all"]["fact_recall"]


HOLDOUT = load_golden(CORPUS_DIR.parent / "golden_holdout.json") + load_golden(CORPUS_DIR.parent / "golden_holdout2.json")
LINES = [ln for text in CORPUS.values() for ln in text.splitlines()]


def test_holdout_is_separate_and_well_formed():
    assert {q["id"] for q in HOLDOUT}.isdisjoint({q["id"] for q in GOLDEN})
    assert len({q["id"] for q in HOLDOUT}) == len(HOLDOUT)
    assert {q["category"] for q in HOLDOUT} == set(CATEGORIES)
    for name in ("golden_holdout.json", "golden_holdout2.json"):
        assert {q["category"] for q in load_golden(CORPUS_DIR.parent / name)} == set(CATEGORIES)


@pytest.mark.parametrize("q", HOLDOUT, ids=lambda q: q["id"])
def test_holdout_facts_sit_on_one_corpus_line(q):
    # A fact is only countable if some line of the corpus holds all its terms.
    for d in q["supporting_docs"]:
        assert d in CORPUS, d
    for fact in q["facts"]:
        assert any(fact_found(fact, ln) for ln in LINES), fact
