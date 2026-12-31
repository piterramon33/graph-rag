"""Command line: ingest, ask, eval, stats."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import CORPUS_DIR, INDEX_DIR, MODEL, RESULTS_DIR


def _llm(cap: float, cache_dir: Path | None = None):
    from .llm import AnthropicLLM, Budget

    if cache_dir is None:
        return AnthropicLLM(Budget(cap_usd=cap), model=MODEL)
    return AnthropicLLM(Budget(cap_usd=cap), model=MODEL, cache_dir=cache_dir)


def cmd_ingest(a: argparse.Namespace) -> int:
    from .ingest import run

    report = run(_llm(a.max_usd), Path(a.corpus), Path(a.index))
    print(json.dumps(report["spend"]["total"], indent=1))
    return 0


def cmd_ask(a: argparse.Namespace) -> int:
    from .answer import answer, offline_answer
    from .index import Index
    from .retrieval import baseline, graph_search
    from .viz import to_dot, to_text

    index = Index.load(Path(a.index), use_dense=not a.no_dense)
    ret = baseline(index, a.question) if a.mode == "baseline" else graph_search(index, a.question, a.mode)
    if a.offline:
        ans = offline_answer(ret)
    else:
        llm = _llm(a.max_usd)
        ans = answer(llm, a.question, ret)
    print(f"[{ret.system}/{ret.mode}] seeds: {', '.join(ret.seeds) or '-'}\n")
    print(ans.text)
    if ans.invalid_citations:
        print(f"\nwarning: cited ids not in the context: {ans.invalid_citations}")
    if ret.system == "graph":
        print("\nSubgraph behind the answer:")
        print(to_text(index, ret))
        if a.dot:
            Path(a.dot).write_text(to_dot(index, ret), encoding="utf-8")
            print(f"\nDOT written to {a.dot}")
    if a.show_context:
        print("\n--- context ---\n" + ret.context)
    if ans.record:
        r = ans.record
        print(f"\n{r.input_tokens} in / {r.output_tokens} out tokens, ${r.cost_usd:.4f}, {r.latency_s:.1f}s{' (cached)' if r.cached else ''}")
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    from .evaluate import full_eval, load_golden, markdown_table, retrieval_eval
    from .index import Index

    index = Index.load(Path(a.index), use_dense=not a.no_dense)
    golden = load_golden(Path(a.golden)) if a.golden else load_golden()
    if a.only:
        golden = [q for q in golden if q["id"] in set(a.only.split(","))]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.retrieval_only:
        res = retrieval_eval(index, golden, dense=not a.no_dense)
        name = "retrieval_eval_dense.json" if res["dense"] else "retrieval_eval.json"
        (out_dir / name).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(markdown_table(res["summary"], [("fact_recall", "fact recall", ".2f"), ("context_chars", "context chars", ".0f")]))
        if a.check:
            return _check(res, json.loads(Path(a.check).read_text(encoding="utf-8")))
        return 0
    systems = a.systems.split(",") if a.systems else None
    cache_dir = Path(a.cache_dir) if a.cache_dir else None
    res = full_eval(_llm(a.max_usd, cache_dir), index, golden, dense=not a.no_dense, systems=systems)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out_dir / f"full_eval_{stamp}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "full_eval_latest.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(
        markdown_table(
            res["summary"],
            [("correct", "answer correctness", ".2f"), ("fact_recall", "fact recall", ".2f"),
             ("answer_cost_usd", "$/query", ".4f"), ("latency_s", "latency s", ".1f"), ("input_tokens", "input tok", ".0f")],
        )
    )
    print(json.dumps(res["spend"], indent=1))
    return 0


def _check(res: dict, ref: dict, tol: float = 0.02) -> int:
    """Fail if any system/category fact recall drops below the committed reference run."""
    bad = []
    for system, cats in ref["summary"].items():
        for cat, vals in cats.items():
            now = res["summary"].get(system, {}).get(cat, {}).get("fact_recall")
            if now is None or now + tol < vals["fact_recall"]:
                bad.append(f"{system}/{cat}: {now} < {vals['fact_recall']}")
    if bad:
        print("retrieval regression:\n" + "\n".join(bad))
        return 1
    print("retrieval check passed")
    return 0


def cmd_stats(a: argparse.Namespace) -> int:
    from collections import Counter

    from .index import Index

    index = Index.load(Path(a.index), use_dense=False)
    g = index.graph
    print(f"{len(index.chunks)} chunks, {g.number_of_nodes()} entities, {g.number_of_edges()} relations, {len(index.communities)} communities")
    print("entity types:", dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()))
    print("top relations:", dict(Counter(d["relation"] for _, _, d in g.edges(data=True)).most_common(12)))
    for c in index.communities:
        print(f"C{c.id} ({len(c.members)}, importance {c.importance}): {c.title}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="graphrag-qa", description=__doc__)
    p.add_argument("--index", default=str(INDEX_DIR))
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="build the knowledge graph with Claude (paid)")
    s.add_argument("--corpus", default=str(CORPUS_DIR))
    s.add_argument("--max-usd", type=float, required=True, help="hard spending cap for this run")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("ask", help="answer one question")
    s.add_argument("question")
    s.add_argument("--mode", choices=["auto", "local", "global", "baseline"], default="auto")
    s.add_argument("--offline", action="store_true", help="no model call: print the top evidence")
    s.add_argument("--max-usd", type=float, default=0.25)
    s.add_argument("--dot", help="write the subgraph as Graphviz DOT")
    s.add_argument("--show-context", action="store_true")
    s.add_argument("--no-dense", action="store_true")
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("eval", help="golden-set comparison of graph RAG and plain RAG")
    s.add_argument("--retrieval-only", action="store_true", help="free, deterministic: fact recall of each context")
    s.add_argument("--check", help="with --retrieval-only: fail on a drop below this reference JSON")
    s.add_argument("--max-usd", type=float, default=0.0)
    s.add_argument("--only", help="comma-separated question ids")
    s.add_argument("--golden", help="question file (default: data/golden.json)")
    s.add_argument("--no-dense", action="store_true")
    s.add_argument("--out", default=str(RESULTS_DIR))
    s.add_argument("--systems", help="comma-separated subset of baseline@k8,baseline@k16,graph")
    s.add_argument("--cache-dir", help="LLM cache folder; an empty one makes every call again, to measure run-to-run variation")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("stats", help="graph and community statistics")
    s.set_defaults(fn=cmd_stats)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
