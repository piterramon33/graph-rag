"""The subgraph behind an answer, as Graphviz DOT (Streamlit renders DOT without a system install) or text."""

from __future__ import annotations

from collections import Counter

from .index import Index
from .retrieval import Retrieved

TYPE_COLOURS = {
    "DRUG": "#4C78A8",
    "PROTEIN_TARGET": "#F58518",
    "CONDITION": "#E45756",
    "SIDE_EFFECT": "#B279A2",
    "ORGANIZATION": "#54A24B",
    "PERSON": "#EECA3B",
    "CLINICAL_TRIAL": "#72B7B2",
    "REGULATORY_ACTION": "#9D755D",
    "EVENT": "#BAB0AC",
    "LOCATION": "#D3D3D3",
    "OTHER": "#D3D3D3",
}


def _q(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def edges_used(index: Index, ret: Retrieved) -> list[tuple[str, str, dict]]:
    ids = set(ret.edges)
    return [(s, t, d) for s, t, d in index.graph.edges(data=True) if d["id"] in ids]


def to_dot(index: Index, ret: Retrieved, max_edges: int = 60) -> str:
    g = index.graph
    lines = ["digraph G {", '  graph [rankdir=LR, overlap=false, fontsize=10];', '  node [style=filled, fontname="Helvetica", fontsize=10];']
    if ret.mode == "global":
        chosen = [c for c in index.communities if c.id in set(ret.communities)]
        where = {m: c.id for c in chosen for m in c.members}
        for c in chosen:
            lines.append(f'  c{c.id} [label={_q(f"C{c.id}: {c.title}")}, shape=box, fillcolor="#E8EEF7"];')
        links: Counter = Counter()
        for s, t in g.edges():
            a, b = where.get(s), where.get(t)
            if a is not None and b is not None and a != b:
                links[tuple(sorted((a, b)))] += 1
        for (a, b), n in sorted(links.items()):
            lines.append(f'  c{a} -> c{b} [dir=none, label="{n}", penwidth={min(1 + n / 2, 5):.1f}];')
    else:
        es = edges_used(index, ret)[:max_edges]
        nodes = {n for s, t, _ in es for n in (s, t)} | {n for n in ret.nodes[:10]}
        seeds = {s for s in ret.seeds if not s.startswith("type:")}
        for n in sorted(nodes):
            d = g.nodes[n]
            pen = ", penwidth=3" if n in seeds else ""
            lines.append(f'  {_q(n)} [label={_q(d["name"])}, fillcolor="{TYPE_COLOURS.get(d.get("type"), "#D3D3D3")}"{pen}];')
        for s, t, d in es:
            lines.append(f'  {_q(s)} -> {_q(t)} [label={_q(d["relation"].lower())}, fontsize=8];')
    lines.append("}")
    return "\n".join(lines)


def to_text(index: Index, ret: Retrieved, max_edges: int = 25) -> str:
    g = index.graph
    if ret.mode == "global":
        chosen = [c for c in index.communities if c.id in set(ret.communities)]
        return "\n".join(f"C{c.id} [{len(c.members)} entities] {c.title}" for c in chosen)
    es = edges_used(index, ret)
    out = [f"{g.nodes[s]['name']} -[{d['relation']}]-> {g.nodes[t]['name']}  ({d['chunk_id']})" for s, t, d in es[:max_edges]]
    if len(es) > max_edges:
        out.append(f"... {len(es) - max_edges} more relations")
    return "\n".join(out)
