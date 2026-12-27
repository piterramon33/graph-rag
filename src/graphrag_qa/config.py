"""Paths, model choice and prices. Everything tunable lives here."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
INDEX_DIR = DATA_DIR / "index"
CACHE_DIR = DATA_DIR / "cache"
GOLDEN_PATH = DATA_DIR / "golden.json"
RESULTS_DIR = ROOT / "results"

MODEL = os.environ.get("GRAPHRAG_MODEL", "claude-opus-5-5")

# USD per million tokens. Cache writes bill at 1.25x input, cache reads at 0.1x.
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00},
    "claude-opus-5-6": {"input": 4.00, "output": 20.00},
    "claude-sonnet-5-6": {"input": 2.00, "output": 10.00},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
}

# Local MiniLM ONNX folder (Chroma's copy). Dense retrieval is optional; BM25 always runs.
DEFAULT_EMBED_PATH = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx"


@dataclass(frozen=True)
class RetrievalSettings:
    # Same answer model and prompt for both systems; the context differs.
    baseline_top_k: int = 8
    graph_context_chars: int = 12000
    # Global mode reads every community report, so it gets room for all of them plus the bridge list.
    global_context_chars: int = 20000
    max_hops: int = 2
    max_relations: int = 45
    max_passages: int = 5
    # Local mode also takes this many passages from plain text search (hybrid).
    hybrid_text_passages: int = 5
    max_paths: int = 12
    global_max_communities: int = 12


SETTINGS = RetrievalSettings()


def embed_path() -> Path | None:
    """Folder of the local embedding model, or None when dense retrieval is off."""
    if os.environ.get("GRAPHRAG_NO_DENSE") == "1":
        return None
    raw = os.environ.get("GRAPHRAG_EMBED_PATH")
    path = Path(raw) if raw else DEFAULT_EMBED_PATH
    return path if (path / "model.onnx").exists() else None
