"""A tiny three-document corpus and a scripted fake model, so the full pipeline runs offline."""

from __future__ import annotations

import json
import re

import pytest

from graphrag_qa.llm import FakeLLM

DOCS = {
    "drug-alpha": "# Alphazol\n\nAlphazol is made by Acme Pharma. It inhibits the ZX-1 kinase.\n\nSide effects include liver toxicity.",
    "drug-beta": "# Betamab\n\nBetamab is an antibody from Bolt Bio that targets ZX-1 kinase. Its main side effect is hepatotoxicity.",
    "person-cara": "# Cara Dunn\n\nDr. Cara Dunn discovered ZX-1 kinase at Delta University in 2015.",
}

EXTRACTIONS = {
    "drug-alpha": {
        "entities": [
            {"name": "Alphazol", "type": "DRUG", "description": "Kinase inhibitor made by Acme Pharma.", "chunk_ids": ["drug-alpha#1"]},
            {"name": "Acme Pharma", "type": "ORGANIZATION", "description": "Makes Alphazol.", "chunk_ids": ["drug-alpha#1"]},
            {"name": "ZX-1 kinase", "type": "PROTEIN_TARGET", "description": "Target of Alphazol.", "chunk_ids": ["drug-alpha#1"]},
            {"name": "liver toxicity", "type": "SIDE_EFFECT", "description": "Side effect of Alphazol.", "chunk_ids": ["drug-alpha#1"]},
        ],
        "relations": [
            {"source": "Alphazol", "target": "Acme Pharma", "relation": "developed by", "description": "Alphazol is made by Acme Pharma.", "chunk_id": "drug-alpha#1"},
            {"source": "Alphazol", "target": "ZX-1 kinase", "relation": "TARGETS", "description": "Alphazol inhibits ZX-1 kinase.", "chunk_id": "drug-alpha#1"},
            {"source": "Alphazol", "target": "liver toxicity", "relation": "HAS_SIDE_EFFECT", "description": "Alphazol can cause liver toxicity.", "chunk_id": "drug-alpha#1"},
            {"source": "Alphazol", "target": "Nobody", "relation": "TARGETS", "description": "dangling, must be dropped", "chunk_id": "drug-alpha#1"},
        ],
    },
    "drug-beta": {
        "entities": [
            {"name": "Betamab", "type": "DRUG", "description": "Antibody from Bolt Bio.", "chunk_ids": ["drug-beta#1"]},
            {"name": "Bolt Bio", "type": "ORGANIZATION", "description": "Makes Betamab.", "chunk_ids": ["drug-beta#1"]},
            {"name": "ZX-1 Kinase", "type": "PROTEIN_TARGET", "description": "Target of Betamab.", "chunk_ids": ["drug-beta#1"]},
            {"name": "hepatotoxicity", "type": "SIDE_EFFECT", "description": "Side effect of Betamab.", "chunk_ids": ["drug-beta#1"]},
        ],
        "relations": [
            {"source": "Betamab", "target": "Bolt Bio", "relation": "DEVELOPED_BY", "description": "Betamab is from Bolt Bio.", "chunk_id": "drug-beta#1"},
            {"source": "Betamab", "target": "ZX-1 Kinase", "relation": "TARGETS", "description": "Betamab targets ZX-1 kinase.", "chunk_id": "drug-beta#1"},
            {"source": "Betamab", "target": "hepatotoxicity", "relation": "HAS_SIDE_EFFECT", "description": "Betamab causes hepatotoxicity.", "chunk_id": "drug-beta#1"},
        ],
    },
    "person-cara": {
        "entities": [
            {"name": "Dr. Cara Dunn", "type": "PERSON", "description": "Discovered ZX-1 kinase in 2015.", "chunk_ids": ["person-cara#1"]},
            {"name": "ZX-1 kinase", "type": "PROTEIN_TARGET", "description": "Discovered in 2015.", "chunk_ids": ["person-cara#1"]},
            {"name": "Delta University", "type": "ORGANIZATION", "description": "Where ZX-1 was discovered.", "chunk_ids": ["person-cara#1"]},
        ],
        "relations": [
            {"source": "Dr. Cara Dunn", "target": "ZX-1 kinase", "relation": "DISCOVERED", "description": "Cara Dunn discovered ZX-1 kinase in 2015.", "chunk_id": "person-cara#1"},
            {"source": "Dr. Cara Dunn", "target": "Delta University", "relation": "WORKS_AT", "description": "Cara Dunn works at Delta University.", "chunk_id": "person-cara#1"},
        ],
    },
}


def responder(purpose: str, system: str, user: str, schema: dict | None) -> str:
    if purpose.startswith("extract:"):
        return json.dumps(EXTRACTIONS[purpose.split(":", 1)[1]])
    if purpose == "dedup":
        return json.dumps({"groups": [{"canonical": "hepatotoxicity", "names": ["liver toxicity", "hepatotoxicity"]},
                                      {"canonical": "Made Up", "names": ["Not There"]}]})
    if purpose.startswith("community:"):
        ids = sorted(set(re.findall(r"\[([a-z0-9-]+#\d+)\]", user)))
        return json.dumps({"title": "ZX-1 drugs", "summary": "Two drugs target ZX-1 kinase.", "importance": 7,
                           "findings": [{"text": "Both drugs cause liver injury.", "chunk_ids": ids + ["bogus#9"]}]})
    if purpose.startswith("answer"):
        ids = re.findall(r"[a-z0-9-]+#\d+", user)
        return f"Alphazol and Betamab share hepatotoxicity [{ids[0]}] [made-up#1]."
    if purpose.startswith("judge"):
        return json.dumps({"score": 2, "missing_points": [], "wrong_claims": [], "rationale": "ok"})
    raise AssertionError(purpose)


@pytest.fixture
def fake_llm(tmp_path):
    return FakeLLM(responder, cache_dir=tmp_path / "cache")


@pytest.fixture
def tiny_corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    for name, text in DOCS.items():
        (d / f"{name}.md").write_text(text, encoding="utf-8")
    return d


@pytest.fixture
def tiny_index(tmp_path, tiny_corpus, fake_llm):
    from graphrag_qa.index import Index
    from graphrag_qa.ingest import run

    out = tmp_path / "index"
    report = run(fake_llm, tiny_corpus, out, log=lambda _: None)
    return Index.load(out, use_dense=False), report
