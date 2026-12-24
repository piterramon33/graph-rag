"""Entity deduplication and the knowledge graph (NetworkX, persisted as JSON)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from .extract import ENTITY_TYPES, Extraction
from .llm import LLM, LLMError
from .text import normalize_name

DEDUP_SYSTEM = """You deduplicate entities in a knowledge graph built from one document collection.
You get every entity name with its type and a short description. Group names that refer to the SAME real-world
thing: spelling variants, abbreviations, a surname used alone, or synonyms such as "liver toxicity" and
"hepatotoxicity". Do not merge things that are merely related (a university and its hospital, a drug and its
target, two different drugs of one class). For each group, choose the clearest full name as canonical.
Only list groups with at least two names. Use the names exactly as given."""

DEDUP_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["groups"],
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["canonical", "names"],
                "properties": {"canonical": {"type": "string"}, "names": {"type": "array", "items": {"type": "string"}}},
            },
        }
    },
}


@dataclass
class Mention:
    name: str
    type: str
    description: str
    chunk_ids: list[str]


@dataclass
class DedupResult:
    # display name of every mention -> canonical display name
    canonical: dict[str, str] = field(default_factory=dict)
    merges: list[dict] = field(default_factory=list)


def _first_by_type_order(types: list[str]) -> str:
    counts = Counter(types)
    return sorted(counts, key=lambda t: (-counts[t], ENTITY_TYPES.index(t)))[0]


def deduplicate(extractions: list[Extraction], llm: LLM | None) -> DedupResult:
    """Two passes: a deterministic normalised-name merge, then Claude groups synonyms and variants."""
    by_key: dict[str, list[Mention]] = defaultdict(list)
    for ex in extractions:
        for e in ex.entities:
            by_key[normalize_name(e["name"])].append(Mention(e["name"], e["type"], e["description"], e["chunk_ids"]))

    res = DedupResult()
    display: dict[str, str] = {}
    for key, ms in by_key.items():
        forms = Counter(m.name for m in ms)
        best = sorted(forms, key=lambda n: (-forms[n], -len(n), n))[0]
        display[key] = best
        for m in ms:
            res.canonical[m.name] = best
        if len(forms) > 1:
            res.merges.append({"canonical": best, "names": sorted(forms), "by": "normalisation"})

    if llm is None or len(display) < 2:
        return res

    lines = []
    for key, best in sorted(display.items(), key=lambda kv: kv[1].lower()):
        ms = by_key[key]
        lines.append(f"- {best} [{_first_by_type_order([m.type for m in ms])}]: {ms[0].description[:140]}")
    try:
        out, _ = llm.generate_json(
            purpose="dedup",
            system=DEDUP_SYSTEM,
            user="Entities:\n" + "\n".join(lines),
            schema=DEDUP_SCHEMA,
            max_tokens=8000,
            effort="low",
        )
    except LLMError:
        return res

    valid = set(display.values())
    for g in out.get("groups", []):
        names = [n for n in g.get("names", []) if n in valid]
        canon = g.get("canonical") if g.get("canonical") in valid else (names[0] if names else None)
        if not canon or len(set(names) | {canon}) < 2:
            continue
        group = sorted(set(names) | {canon})
        for mention_name, current in list(res.canonical.items()):
            if current in group:
                res.canonical[mention_name] = canon
        res.merges.append({"canonical": canon, "names": group, "by": "claude"})
    return res


def build_graph(extractions: list[Extraction], dedup: DedupResult) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    types: dict[str, list[str]] = defaultdict(list)
    for ex in extractions:
        for e in ex.entities:
            canon = dedup.canonical.get(e["name"], e["name"])
            nid = normalize_name(canon)
            types[nid].append(e["type"])
            if nid not in g:
                g.add_node(nid, name=canon, aliases=set(), descriptions=[], chunk_ids=set())
            node = g.nodes[nid]
            if e["name"] != canon:
                node["aliases"].add(e["name"])
            if e["description"] and e["description"] not in node["descriptions"]:
                node["descriptions"].append(e["description"])
            node["chunk_ids"].update(e["chunk_ids"])
    for nid, ts in types.items():
        g.nodes[nid]["type"] = _first_by_type_order(ts)

    seen: set[tuple] = set()
    n = 0
    for ex in extractions:
        for r in ex.relations:
            s = normalize_name(dedup.canonical.get(r["source"], r["source"]))
            t = normalize_name(dedup.canonical.get(r["target"], r["target"]))
            if s == t or s not in g or t not in g:
                continue
            sig = (s, t, r["relation"], r["chunk_id"])
            if sig in seen:
                continue
            seen.add(sig)
            n += 1
            g.add_edge(s, t, id=f"R{n}", relation=r["relation"], description=r["description"], chunk_id=r["chunk_id"])
    return g


def save_graph(g: nx.MultiDiGraph, path: Path, merges: list[dict] | None = None) -> None:
    nodes = []
    for nid, d in sorted(g.nodes(data=True)):
        nodes.append(
            {
                "id": nid,
                "name": d["name"],
                "type": d.get("type", "OTHER"),
                "aliases": sorted(d.get("aliases", [])),
                "descriptions": d.get("descriptions", []),
                "chunk_ids": sorted(d.get("chunk_ids", [])),
            }
        )
    edges = [{"source": s, "target": t, **d} for s, t, d in g.edges(data=True)]
    edges.sort(key=lambda e: int(e["id"][1:]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"nodes": nodes, "edges": edges, "merges": merges or []}, indent=1, ensure_ascii=False), encoding="utf-8"
    )


def load_graph(path: Path) -> nx.MultiDiGraph:
    data = json.loads(path.read_text(encoding="utf-8"))
    g = nx.MultiDiGraph()
    for n in data["nodes"]:
        g.add_node(
            n["id"],
            name=n["name"],
            type=n["type"],
            aliases=set(n["aliases"]),
            descriptions=n["descriptions"],
            chunk_ids=set(n["chunk_ids"]),
        )
    for e in data["edges"]:
        attrs = {k: v for k, v in e.items() if k not in ("source", "target")}
        g.add_edge(e["source"], e["target"], **attrs)
    return g


def undirected(g: nx.MultiDiGraph) -> nx.Graph:
    """Simple undirected view; edge weight = number of relations between the two entities."""
    u = nx.Graph()
    u.add_nodes_from(g.nodes(data=True))
    for s, t in g.edges():
        if u.has_edge(s, t):
            u[s][t]["weight"] += 1
        else:
            u.add_edge(s, t, weight=1)
    return u
