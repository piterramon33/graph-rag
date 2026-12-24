"""Everything the query side needs, loaded once: chunks, BM25, optional dense vectors, graph, communities."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import networkx as nx
import numpy as np

from .communities import Community, load_communities
from .config import INDEX_DIR, embed_path
from .corpus import Chunk, read_chunks
from .graph import load_graph, undirected
from .text import BM25, tokenize


class Embedder:
    """Local MiniLM through fastembed, loaded from a folder on disk (no download)."""

    def __init__(self, path: Path):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", specific_model_path=str(path))

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)


@dataclass
class Index:
    chunks: list[Chunk]
    graph: nx.MultiDiGraph
    communities: list[Community]
    use_dense: bool = True
    _embedder: Embedder | None = field(default=None, repr=False)

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR, use_dense: bool = True) -> "Index":
        return cls(
            chunks=read_chunks(index_dir / "chunks.json"),
            graph=load_graph(index_dir / "graph.json"),
            communities=load_communities(index_dir / "communities.json"),
            use_dense=use_dense,
        )

    @cached_property
    def chunk_by_id(self) -> dict[str, Chunk]:
        return {c.id: c for c in self.chunks}

    @cached_property
    def chunk_bm25(self) -> BM25:
        return BM25([tokenize(f"{c.title} {c.text}") for c in self.chunks])

    @cached_property
    def ugraph(self) -> nx.Graph:
        return undirected(self.graph)

    @cached_property
    def embedder(self) -> Embedder | None:
        if self._embedder is not None:
            return self._embedder
        path = embed_path() if self.use_dense else None
        if path is None:
            return None
        try:
            return Embedder(path)
        except Exception:  # noqa: BLE001 - dense retrieval is optional; fall back to BM25 only
            return None

    @cached_property
    def chunk_vectors(self) -> np.ndarray | None:
        if self.embedder is None:
            return None
        return self.embedder.embed([f"{c.title}. {c.text}" for c in self.chunks])

    @property
    def dense_enabled(self) -> bool:
        return self.chunk_vectors is not None
