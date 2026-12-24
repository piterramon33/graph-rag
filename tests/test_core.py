import pytest

from graphrag_qa.config import CORPUS_DIR
from graphrag_qa.corpus import MAX_CHUNK_WORDS, chunk_document, load_corpus
from graphrag_qa.llm import Budget, BudgetExceeded, FakeLLM, price_usage
from graphrag_qa.text import BM25, normalize_name, rrf, tokenize


def test_normalize_name():
    assert normalize_name("Dr. Anselm Okoro") == "anselm okoro"
    assert normalize_name("Kessler's arteritis") == "kessler arteritis"
    assert normalize_name("The KRN-7 Kinase") == "krn 7 kinase"


def test_bm25_and_rrf():
    docs = [tokenize(t) for t in ["the cat sat", "dogs bark loudly", "a cat and a dog"]]
    top = BM25(docs).top(tokenize("cat"), 3)
    assert {i for i, _ in top} == {0, 2}
    assert rrf([[0, 1, 2], [2, 0, 1]])[0] == 0


def test_chunking_real_corpus():
    chunks = load_corpus(CORPUS_DIR)
    assert len({c.doc_id for c in chunks}) == 33
    assert len({c.id for c in chunks}) == len(chunks)
    for c in chunks:
        assert c.text and "#" not in c.text[:1]


def test_chunk_split_on_paragraphs():
    para = " ".join(["word"] * 60)
    chunks = chunk_document("d", f"# T\n\n{para}\n\n{para}\n\nshort")
    assert [c.id for c in chunks] == ["d#1", "d#2"]
    assert all(len(c.text.split()) <= MAX_CHUNK_WORDS + 5 for c in chunks)


def test_price_usage():
    # 1M input + 1M output on Opus 5.5 = 4 + 20 dollars
    assert price_usage("claude-opus-5-5", 1_000_000, 1_000_000) == pytest.approx(24.0)
    assert price_usage("claude-opus-5-5", 0, 0, cache_read=1_000_000) == pytest.approx(0.4)


def test_budget_refuses_worst_case():
    b = Budget(cap_usd=0.05)
    b.reserve("claude-opus-5-5", 3000, 1000)  # ~0.02 worst case: allowed
    b.charge(0.04)
    with pytest.raises(BudgetExceeded):
        b.reserve("claude-opus-5-5", 3000, 1000)


def test_cache_hit_costs_nothing(tmp_path):
    calls = []

    def responder(purpose, system, user, schema):
        calls.append(purpose)
        return "hi"

    llm = FakeLLM(responder, cache_dir=tmp_path)
    llm.generate(purpose="p", system="s", user="u", max_tokens=10)
    spent = llm.budget.spent_usd
    _, rec = llm.generate(purpose="p", system="s", user="u", max_tokens=10)
    assert rec.cached and len(calls) == 1 and llm.budget.spent_usd == spent
