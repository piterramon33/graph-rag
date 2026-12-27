"""Three ways to build the answer context from the same corpus.

- `baseline`: plain RAG, top-k chunks by BM25 (+ dense MiniLM, fused with RRF, when available).
- `local`: entity-neighbourhood search over the knowledge graph: linked entities, paths between them,
  shared neighbours, ranked relationships and the source passages behind them.
- `global`: community reports (Louvain communities summarised at ingestion time).
"""

from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations, zip_longest

import networkx as nx
import numpy as np

from .config import SETTINGS
from .index import Index
from .text import contains_phrase, normalize_name, rrf, tokenize, BM25

TYPE_WORDS = {
    "DRUG": ["treatment", "treatments", "drug", "drugs", "medicine", "medicines", "therapy", "therapies", "compound", "compounds", "product", "products", "inhibitor", "inhibitors"],
    "SIDE_EFFECT": ["side effect", "side effects", "adverse effect", "adverse effects", "adverse event", "adverse events", "toxicity", "safety"],
    "CLINICAL_TRIAL": ["trial", "trials", "study", "studies"],
    "ORGANIZATION": ["company", "companies", "organisation", "organisations", "organization", "organizations", "sponsor", "sponsors", "institution", "institutions", "regulator", "university"],
    "PERSON": ["researcher", "researchers", "scientist", "scientists", "investigator", "investigators", "founder", "founders", "people"],
    "PROTEIN_TARGET": ["protein", "proteins", "target", "targets", "receptor", "receptors", "kinase", "kinases", "mechanism", "mechanisms"],
    "CONDITION": ["condition", "conditions", "disease", "diseases", "indication", "indications", "disorder", "disorders"],
    "REGULATORY_ACTION": ["regulatory", "regulation", "regulations", "requirement", "requirements", "approval", "approvals", "label", "rule", "rules", "monitoring"],
    "EVENT": ["recall", "recalls", "manufacturing", "acquisition", "acquisitions", "partnership", "partnerships", "deal", "deals", "agreement", "agreements"],
}

GENERIC_NAME_TOKENS = frozenset(
    """university hospital clinical institute pharma therapeutics biologics labs lab agency regulatory syndrome
    receptor kinase trial study disorder disease anemia arteritis fever virus plant report bulletin research
    centre center department unit company group phase dr""".split()
)

GLOBAL_PATTERNS = re.compile(
    r"\b(main|key|major|recurring|common|overall|general)\s+(?:\w+\s+)?(themes?|topics?|trends?|concerns?|patterns?)\b"
    r"|\bacross (the |this )?(corpus|collection|documents|portfolio)\b|\bsummari[sz]e\b|\blandscape\b|\bas a whole\b"
    r"|\boverview\b|\boverall\b"
    r"|\bhow is .* organi[sz]ed\b|\bwhat role does\b|\bwhat (business|kinds of) events\b",
    re.I,
)


@dataclass
class Retrieved:
    system: str
    mode: str
    context: str
    chunk_ids: list[str] = field(default_factory=list)
    nodes: list[str] = field(default_factory=list)
    edges: list[str] = field(default_factory=list)  # relation ids
    communities: list[int] = field(default_factory=list)
    seeds: list[str] = field(default_factory=list)
    latency_s: float = 0.0


# ---------------------------------------------------------------- baseline


def baseline(index: Index, question: str, k: int = SETTINGS.baseline_top_k, *, dense: bool = True) -> Retrieved:
    start = time.perf_counter()
    n = len(index.chunks)
    rankings = [[i for i, _ in index.chunk_bm25.top(tokenize(question), n)]]
    if dense and index.dense_enabled:
        q = index.embedder.embed([question])[0]
        rankings.append(list(np.argsort(-(index.chunk_vectors @ q))))
    order = rrf(rankings) if len(rankings) > 1 else rankings[0]
    picked = [index.chunks[i] for i in order[:k]]
    ctx = "\n\n".join(f"[{c.id}] ({c.title})\n{c.text}" for c in picked)
    mode = "bm25+dense" if len(rankings) > 1 else "bm25"
    return Retrieved("baseline", mode, ctx, [c.id for c in picked], latency_s=round(time.perf_counter() - start, 4))


# ---------------------------------------------------------------- entity linking


def _name_forms(g: nx.MultiDiGraph, nid: str) -> list[str]:
    d = g.nodes[nid]
    return [normalize_name(f) for f in [d["name"], *sorted(d.get("aliases", []))] if f]


def link_entities(index: Index, question: str) -> tuple[list[str], set[str]]:
    """Named entities mentioned in the question, and entity types the question asks about."""
    g = index.graph
    qn = normalize_name(question)
    matched: dict[str, str] = {}
    forms = {nid: _name_forms(g, nid) for nid in g.nodes}
    for nid, fs in forms.items():
        for form in fs:
            if len(form) >= 3 and contains_phrase(qn, form):
                if len(form) > len(matched.get(nid, "")):
                    matched[nid] = form
    # Name-like words: capitalised mid-sentence ("Okoro", "Brightwater") or containing a digit ("KRN-7").
    # Only these are matched against parts of entity names, so "drugs" or "trials" never link a node.
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\u2019-]*", question)
    for i, w in enumerate(words):
        if not ((i > 0 and w[0].isupper()) or any(ch.isdigit() for ch in w)):
            continue
        key = normalize_name(w)
        if len(key) < 3 or key in GENERIC_NAME_TOKENS or key.isdigit():
            continue
        nids = {nid for nid, fs in forms.items() if any(contains_phrase(f, key) for f in fs)}
        if 0 < len(nids) <= 2:
            for nid in nids:
                matched.setdefault(nid, key)
    # Drop a match whose phrase sits inside a longer matched phrase ("calder bay university" in "... hospital").
    named = [
        nid
        for nid, form in matched.items()
        if not any(o != nid and len(of) > len(form) and contains_phrase(of, form) for o, of in matched.items())
    ]
    named.sort(key=lambda n: (-len(matched[n]), n))

    ql = question.lower()
    types = {t for t, words in TYPE_WORDS.items() if any(re.search(rf"\b{re.escape(w)}\b", ql) for w in words)}
    return named, types


# ---------------------------------------------------------------- local search

GRAPH_NOTE = (
    "Note: each relationship, path and shared-entity line below was extracted from the source passage it cites. "
    "Treat it as a fact stated in that passage, and cite that passage."
)


def _between(g: nx.MultiDiGraph, x: str, y: str) -> list[dict]:
    """All relations between two entities, either direction."""
    out = list((g.get_edge_data(x, y) or {}).values()) + list((g.get_edge_data(y, x) or {}).values())
    return sorted(out, key=lambda d: int(d["id"][1:]))


def _edge_line(g: nx.MultiDiGraph, s: str, t: str, d: dict) -> str:
    return f"({d['id']}) {g.nodes[s]['name']} -[{d['relation']}]-> {g.nodes[t]['name']}: {d['description']} [{d['chunk_id']}]"


def local(index: Index, question: str, budget: int = SETTINGS.graph_context_chars) -> Retrieved:
    start = time.perf_counter()
    g, u = index.graph, index.ugraph
    named, qtypes = link_entities(index, question)
    type_seeds = sorted(n for n in g.nodes if g.nodes[n].get("type") in qtypes) if qtypes else []

    if not named and not type_seeds:
        # Fall back to the entities whose descriptions best match the question.
        docs = [tokenize(f"{d['name']} {' '.join(d.get('descriptions', []))}") for _, d in g.nodes(data=True)]
        ids = list(g.nodes)
        named = [ids[i] for i, _ in BM25(docs).top(tokenize(question), 5)]

    # Hop distance from the named seeds; type seeds count as distance 1.
    dist: dict[str, int] = {}
    for s in named:
        for n, h in nx.single_source_shortest_path_length(u, s, cutoff=SETTINGS.max_hops).items():
            dist[n] = min(dist.get(n, 99), h)
    for s in type_seeds:
        dist[s] = min(dist.get(s, 99), 1 if named else 0)
        for n in u.neighbors(s):
            dist[n] = min(dist.get(n, 99), 2 if named else 1)

    # Paths between named seeds: the "what connects X to Y" evidence.
    path_lines: list[str] = []
    path_edges: set[tuple[str, str]] = set()
    for a, b in combinations(named[:4], 2):
        try:
            paths = list(nx.all_simple_paths(u, a, b, cutoff=4))
        except nx.NodeNotFound:
            continue
        paths.sort(key=lambda p: (len(p), p))
        for p in paths[: max(2, SETTINGS.max_paths // 3)]:
            hops = []
            for x, y in zip(p, p[1:]):
                path_edges.add(frozenset((x, y)))
                labels = sorted({f"{d['relation']} [{d['chunk_id']}]" for d in _between(g, x, y)})
                hops.append(f"{g.nodes[x]['name']} -[{' / '.join(labels[:2])}]- ")
            path_lines.append("".join(hops) + g.nodes[p[-1]]["name"])

    # Shared neighbours: entities connected to two or more seeds ("which drugs share a side effect").
    seed_pool = named if len(named) >= 2 else (type_seeds or named)
    shared_lines: list[str] = []
    if len(seed_pool) >= 2:
        counts: dict[str, set[str]] = defaultdict(set)
        for s in seed_pool:
            for n in u.neighbors(s):
                if n not in seed_pool or g.nodes[n].get("type") != g.nodes[s].get("type"):
                    counts[n].add(s)
        shared = [(n, ss) for n, ss in counts.items() if len(ss) >= 2]
        pref = qtypes - {g.nodes[seed_pool[0]].get("type")}
        shared.sort(key=lambda x: (g.nodes[x[0]].get("type") not in pref, -len(x[1]), g.nodes[x[0]]["name"]))
        for n, ss in shared[:20]:
            ev = [ds[0]["chunk_id"] for s in sorted(ss) if (ds := _between(g, n, s))]
            # Keep the relation label: "connected to" alone made the model hedge ("linked to KRN-7").
            names = ", ".join(
                f"{g.nodes[s]['name']} ({'/'.join(sorted({d['relation'] for d in _between(g, n, s)}))})"
                for s in sorted(ss, key=lambda x: g.nodes[x]["name"])
            )
            shared_lines.append(
                f"{g.nodes[n]['name']} [{g.nodes[n].get('type')}] is connected to: {names} [{', '.join(sorted(set(ev)))}]"
            )
            path_edges.update(frozenset((n, s)) for s in ss)

    # Rank relationships inside the neighbourhood.
    cand = [(s, t, d) for s, t, d in g.edges(data=True) if s in dist and t in dist]
    rel_bm25 = BM25([tokenize(f"{g.nodes[s]['name']} {d['relation']} {g.nodes[t]['name']} {d['description']}") for s, t, d in cand])
    lex = rel_bm25.scores(tokenize(question)) if cand else []
    top_lex = max(lex) if lex else 0.0
    named_set, type_set = set(named), set(type_seeds)
    scored = []
    for (s, t, d), ls in zip(cand, lex):
        sc = 2.0 * (ls / top_lex if top_lex else 0.0)
        sc += 3.0 * ((s in named_set) + (t in named_set))
        if (s in type_set or t in type_set) and {g.nodes[s].get("type"), g.nodes[t].get("type")} & qtypes:
            sc += 1.5
        if frozenset((s, t)) in path_edges:
            sc += 2.5
        sc -= 0.5 * min(dist[s], dist[t])
        scored.append((sc, s, t, d))
    scored.sort(key=lambda x: (-x[0], int(x[3]["id"][1:])))
    chosen = scored[: SETTINGS.max_relations]

    # Passages behind the best relationships (and the named entities themselves).
    pw: Counter[str] = Counter()
    for sc, s, t, d in chosen:
        pw[d["chunk_id"]] += max(sc, 0.1)
    for s in named:
        for cid in g.nodes[s].get("chunk_ids", []):
            pw[cid] += 1.0
    graph_passages = [cid for cid, _ in sorted(pw.items(), key=lambda x: (-x[1], x[0]))[: SETTINGS.max_passages]]
    # Hybrid: interleave the passages a plain text search finds, so a fact the graph stores but did not
    # rank (an entity description, a figure) still reaches the model through its source passage.
    text_passages = baseline(index, question, k=SETTINGS.hybrid_text_passages).chunk_ids
    passages: list[str] = []
    for pair in zip_longest(text_passages, graph_passages):
        for cid in pair:
            if cid and cid not in passages:
                passages.append(cid)

    nodes_in = []
    for n in named + [x for _, s, t, _ in chosen for x in (s, t)]:
        if n not in nodes_in:
            nodes_in.append(n)

    # Without this note the model treated relation lines as weaker than passages ("can only be inferred").
    sections: list[str] = [GRAPH_NOTE]
    used = len(GRAPH_NOTE) + 2

    def add(title: str, lines: list[str], cap: int) -> list[str]:
        nonlocal used
        kept = []
        size = len(title) + 2
        for ln in lines:
            if size + len(ln) + 1 > cap or used + size + len(ln) + 1 > budget:
                break
            kept.append(ln)
            size += len(ln) + 1
        if kept:
            sections.append(title + "\n" + "\n".join(kept))
            used += size
        return kept

    def aka(n: str) -> str:
        al = sorted(g.nodes[n].get("aliases", []))
        return f" (also: {', '.join(al)})" if al else ""

    ent_lines = [
        f"- {g.nodes[n]['name']}{aka(n)} [{g.nodes[n].get('type')}]: {(g.nodes[n].get('descriptions') or [''])[0][:220]}"
        for n in nodes_in[:25]
    ]
    # Passages come before the relationship list and have a reserved share: before, they got whatever
    # the graph sections left over, often nothing.
    add("Entities:", ent_lines, 1800)
    add("Paths between the entities in the question:", [f"- {p}" for p in path_lines[: SETTINGS.max_paths]], 1400)
    add("Entities shared by several of the entities asked about:", [f"- {x}" for x in shared_lines], 1800)
    kept_pass = add(
        "Source passages:",
        [f"[{cid}] ({index.chunk_by_id[cid].title})\n{index.chunk_by_id[cid].text}" for cid in passages if cid in index.chunk_by_id],
        5200,
    )
    kept_rel = add("Relationships:", [f"- {_edge_line(g, s, t, d)}" for _, s, t, d in chosen], 3200)

    kept_ids = {ln.split(")", 1)[0].lstrip("- (") for ln in kept_rel}
    edge_ids = [d["id"] for _, _, _, d in chosen if d["id"] in kept_ids]
    chunk_ids = sorted(set(re.findall(r"\[([a-z0-9-]+#\d+)", "\n".join(sections))))
    return Retrieved(
        "graph",
        "local",
        "\n\n".join(sections),
        chunk_ids,
        nodes=nodes_in[:40],
        edges=edge_ids,
        seeds=named + [f"type:{t}" for t in sorted(qtypes)],
        latency_s=round(time.perf_counter() - start, 4),
    )


# ---------------------------------------------------------------- global search


def _bridges(index: Index, limit: int = 8) -> list[str]:
    """Entities whose relations reach three or more communities: the links a per-community report cannot see."""
    g = index.graph
    member_of = {m: c.id for c in index.communities for m in c.members}
    rows = []
    for n in g.nodes:
        reach: dict[int, list[str]] = defaultdict(list)
        for s, t, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            other = t if s == n else s
            if other in member_of:
                reach[member_of[other]].append(f"{d['relation']} {g.nodes[other]['name']} [{d['chunk_id']}]")
        if len(reach) >= 3:
            rows.append((-len(reach), g.nodes[n]["name"], n, reach))
    lines = []
    for _, name, n, reach in sorted(rows)[:limit]:
        parts = "; ".join(f"C{cid}: " + ", ".join(sorted(set(v))[:3]) for cid, v in sorted(reach.items()))
        lines.append(f"- {name} [{g.nodes[n].get('type')}] links {len(reach)} communities. {parts}")
    return lines


def global_search(index: Index, question: str, budget: int = SETTINGS.global_context_chars) -> Retrieved:
    start = time.perf_counter()
    cs = index.communities
    docs = [tokenize(f"{c.title} {c.summary} {' '.join(f['text'] for f in c.findings)}") for c in cs]
    lex = BM25(docs).scores(tokenize(question)) if cs else []
    top = max(lex) if lex and max(lex) > 0 else 1.0
    ranked = sorted(range(len(cs)), key=lambda i: (-(cs[i].importance / 10 + lex[i] / top), cs[i].id))
    blocks, used, chosen = [], 0, []
    for i in ranked[: SETTINGS.global_max_communities]:
        c = cs[i]
        lines = [f"Community C{c.id}: {c.title} ({len(c.members)} entities, importance {c.importance})", c.summary]
        lines += [f"- {f['text']} [{', '.join(f['chunk_ids'])}]" for f in c.findings]
        block = "\n".join(lines)
        if used + len(block) > budget:
            continue
        blocks.append(block)
        used += len(block) + 2
        chosen.append(c)
    ctx = "Community reports:\n\n" + "\n\n".join(blocks)
    bridges = _bridges(index)
    if bridges:
        ctx += "\n\nEntities that link several communities:\n" + "\n".join(bridges)
    chunk_ids = sorted({x for c in chosen for f in c.findings for x in f["chunk_ids"]})
    nodes = [m for c in chosen for m in c.members]
    return Retrieved(
        "graph",
        "global",
        ctx,
        chunk_ids,
        nodes=nodes,
        communities=[c.id for c in chosen],
        latency_s=round(time.perf_counter() - start, 4),
    )


def route(question: str, index: Index | None = None) -> str:
    """Global for collection-wide phrasing, or (given an index) for a question that names no entity."""
    if GLOBAL_PATTERNS.search(question):
        return "global"
    if index is not None and not link_entities(index, question)[0]:
        return "global"
    return "local"


def graph_search(index: Index, question: str, mode: str = "auto") -> Retrieved:
    mode = route(question, index) if mode == "auto" else mode
    return global_search(index, question) if mode == "global" else local(index, question)
