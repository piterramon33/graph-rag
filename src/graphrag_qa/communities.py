"""Louvain communities over the entity graph, each summarised by Claude into a cited report."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import networkx as nx

from .graph import undirected
from .llm import LLM, LLMError

MIN_COMMUNITY_SIZE = 3

REPORT_SYSTEM = """You write a report on one community of a knowledge graph: a group of closely connected entities
extracted from a document collection. Use only the entities and relationships given.
- title: a short, specific name for what ties the community together.
- summary: 3-5 sentences on the community's main entities, how they relate, and why the group matters.
- findings: 4-8 key facts. Each cites the chunk ids (from the relationship lines) that support it.
  Keep concrete figures (amounts, dates, patient numbers, results), and name every drug, trial, organisation
  and business event in the community: a reader of the report sees nothing else.
- importance: 1-10, how central this community is to understanding the whole collection."""

REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "summary", "findings", "importance"],
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "importance": {"type": "integer"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "chunk_ids"],
                "properties": {"text": {"type": "string"}, "chunk_ids": {"type": "array", "items": {"type": "string"}}},
            },
        },
    },
}


@dataclass
class Community:
    id: int
    members: list[str]
    title: str = ""
    summary: str = ""
    findings: list[dict] = field(default_factory=list)
    importance: int = 0
    chunk_ids: list[str] = field(default_factory=list)


def detect(g: nx.MultiDiGraph, seed: int = 42, resolution: float = 1.0) -> list[list[str]]:
    """Deterministic Louvain partition, largest community first."""
    u = undirected(g)
    if u.number_of_edges() == 0:
        return [[n] for n in sorted(u.nodes)]
    parts = nx.community.louvain_communities(u, weight="weight", seed=seed, resolution=resolution)
    return sorted((sorted(p) for p in parts), key=lambda p: (-len(p), p[0]))


def render_community(g: nx.MultiDiGraph, members: list[str]) -> str:
    ms = set(members)
    lines = ["Entities:"]
    for nid in members:
        d = g.nodes[nid]
        lines.append(f"- {d['name']} [{d.get('type', 'OTHER')}]: {' '.join(d.get('descriptions', [])[:2])[:300]}")
    lines.append("\nRelationships (inside the community, then links to outside entities):")
    inside, outside = [], []
    for s, t, d in g.edges(data=True):
        if s in ms or t in ms:
            row = f"- {g.nodes[s]['name']} {d['relation']} {g.nodes[t]['name']}: {d['description']} [{d['chunk_id']}]"
            (inside if (s in ms and t in ms) else outside).append(row)
    return "\n".join(lines + inside + outside[:25])


def summarise(g: nx.MultiDiGraph, parts: list[list[str]], llm: LLM | None) -> list[Community]:
    out: list[Community] = []
    for i, members in enumerate(p for p in parts if len(p) >= MIN_COMMUNITY_SIZE):
        cids = sorted({d["chunk_id"] for s, t, d in g.edges(data=True) if s in members or t in members})
        c = Community(id=i, members=members, chunk_ids=cids)
        if llm is not None:
            try:
                rep, _ = llm.generate_json(
                    purpose=f"community:{i}",
                    system=REPORT_SYSTEM,
                    user=render_community(g, members),
                    schema=REPORT_SCHEMA,
                    max_tokens=6000,
                    effort="low",
                )
                c.title, c.summary, c.importance = rep["title"], rep["summary"], int(rep["importance"])
                c.findings = [
                    {"text": f["text"], "chunk_ids": [x for x in f["chunk_ids"] if x in cids]} for f in rep["findings"]
                ]
            except LLMError as exc:
                c.title, c.summary = f"Community {i}", f"(summary failed: {exc})"
        else:
            names = [g.nodes[m]["name"] for m in members]
            c.title = ", ".join(names[:3])
            c.summary = "Entities: " + ", ".join(names)
        out.append(c)
    return out


def save_communities(cs: list[Community], path: Path) -> None:
    path.write_text(json.dumps([asdict(c) for c in cs], indent=1, ensure_ascii=False), encoding="utf-8")


def load_communities(path: Path) -> list[Community]:
    return [Community(**c) for c in json.loads(path.read_text(encoding="utf-8"))]
