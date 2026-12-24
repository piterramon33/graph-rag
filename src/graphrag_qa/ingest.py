"""Ingestion pipeline: chunk -> extract (Claude) -> deduplicate -> graph -> communities -> summaries."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from itertools import groupby
from pathlib import Path
from typing import Callable

from .communities import detect, save_communities, summarise
from .config import CORPUS_DIR, INDEX_DIR
from .corpus import load_corpus, save_chunks
from .extract import Extraction, extract_document
from .graph import build_graph, deduplicate, save_graph
from .llm import LLM, BudgetExceeded


def run(
    llm: LLM,
    corpus_dir: Path = CORPUS_DIR,
    index_dir: Path = INDEX_DIR,
    log: Callable[[str], None] = print,
) -> dict:
    t0 = time.perf_counter()
    chunks = load_corpus(corpus_dir)
    save_chunks(chunks, index_dir / "chunks.json")
    docs = [list(g) for _, g in groupby(chunks, key=lambda c: c.doc_id)]
    log(f"{len(docs)} documents, {len(chunks)} chunks")

    extractions: list[Extraction] = []
    for i, doc in enumerate(docs, 1):
        try:
            ex = extract_document(llm, doc)
        except BudgetExceeded as exc:
            log(f"stopped: {exc}")
            raise
        extractions.append(ex)
        status = f"error: {ex.error}" if ex.error else f"{len(ex.entities)} entities, {len(ex.relations)} relations"
        log(f"[{i}/{len(docs)}] {doc[0].doc_id}: {status} (spent ${llm.budget.spent_usd:.3f})")
    (index_dir / "extractions.json").write_text(
        json.dumps([asdict(e) for e in extractions], indent=1, ensure_ascii=False), encoding="utf-8"
    )

    dedup = deduplicate(extractions, llm)
    g = build_graph(extractions, dedup)
    save_graph(g, index_dir / "graph.json", dedup.merges)
    log(f"graph: {g.number_of_nodes()} entities, {g.number_of_edges()} relations, {len(dedup.merges)} merges")

    parts = detect(g)
    comms = summarise(g, parts, llm)
    save_communities(comms, index_dir / "communities.json")
    log(f"communities: {len(parts)} found, {len(comms)} summarised")

    raw_mentions = sum(len(e.entities) for e in extractions)
    report = {
        "documents": len(docs),
        "chunks": len(chunks),
        "entity_mentions": raw_mentions,
        "entities": g.number_of_nodes(),
        "relations": g.number_of_edges(),
        "merges": len(dedup.merges),
        "extraction_errors": [e.doc_id for e in extractions if e.error],
        "communities_found": len(parts),
        "communities_summarised": len(comms),
        "model": llm.model,
        "spend": {
            "extraction": llm.spend("extract:"),
            "dedup": llm.spend("dedup"),
            "community_summaries": llm.spend("community:"),
            "total": llm.spend(""),
        },
        "wall_clock_s": round(time.perf_counter() - t0, 1),
    }
    (index_dir / "ingest_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
