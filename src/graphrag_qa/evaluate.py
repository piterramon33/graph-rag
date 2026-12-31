"""Golden-set evaluation: graph RAG vs plain RAG.

Two levels:
- `retrieval_eval` (free, deterministic, runs in CI): did the context contain the facts the question needs?
  A fact counts as retrieved when all of its terms appear together in one line of the context (one
  relationship, path, community finding or source passage), so scattered mentions don't count.
- `full_eval` (paid): answers from both systems with the same model and prompt, graded by a Claude judge
  against the reference answer, plus cost and latency per query.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .answer import answer
from .config import GOLDEN_PATH, SETTINGS
from .index import Index
from .llm import LLM, LLMError
from .retrieval import Retrieved, baseline, graph_search

CATEGORIES = ["multi_hop", "relationship", "global", "single_hop"]

JUDGE_SYSTEM = """You grade an answer to a question about a document collection. Compare it with the reference
answer written by the collection's author, which is complete and correct.
- score 2: correct and covers every key point of the reference.
- score 1: partly correct: some key points are right but others are missing, or one claim is wrong.
- score 0: wrong, mostly missing, or the answer says it cannot answer.
Extra details that do not contradict the reference are fine. Judge content, not style or length."""

JUDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["score", "missing_points", "wrong_claims", "rationale"],
    "properties": {
        "score": {"type": "integer", "enum": [0, 1, 2]},
        "missing_points": {"type": "array", "items": {"type": "string"}},
        "wrong_claims": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
}


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _term_in(term: str, text: str) -> bool:
    return any(alt.lower() in text for alt in term.split("|"))


def fact_found(terms: list[str], text: str) -> bool:
    """All terms (each may list alternatives a|b) co-occur in one line of `text`."""
    for line in text.lower().splitlines():
        if all(_term_in(t, line) for t in terms):
            return True
    return False


def fact_recall(q: dict, text: str) -> float:
    facts = q["facts"]
    return sum(fact_found(f, text) for f in facts) / len(facts) if facts else 1.0


def doc_recall(q: dict, ret: Retrieved) -> float | None:
    docs = q.get("supporting_docs") or []
    if not docs:
        return None
    got = {c.split("#")[0] for c in ret.chunk_ids}
    return sum(d in got for d in docs) / len(docs)


def _systems(index: Index, dense: bool) -> dict:
    # baseline@k8 is a typical RAG setting; baseline@k16 gets about as much context as the graph does.
    return {
        "baseline@k8": lambda q: baseline(index, q, k=8, dense=dense),
        "baseline@k16": lambda q: baseline(index, q, k=16, dense=dense),
        "graph": lambda q: graph_search(index, q, "auto"),
    }


def retrieval_eval(index: Index, golden: list[dict], *, dense: bool = False, ks: tuple[int, ...] = (4, 8, 16)) -> dict:
    """Free: fact and document recall of each system's context. Baseline is scored at several k."""
    systems = {f"baseline@k{k}": (lambda q, k=k: baseline(index, q, k=k, dense=dense)) for k in ks}
    systems["graph-local"] = lambda q: graph_search(index, q, "local")
    systems["graph-global"] = lambda q: graph_search(index, q, "global")
    systems["graph-auto"] = lambda q: graph_search(index, q, "auto")
    rows = []
    for q in golden:
        for name, fn in systems.items():
            ret = fn(q["question"])
            rows.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "system": name,
                    "mode": ret.mode,
                    "fact_recall": round(fact_recall(q, ret.context), 3),
                    "doc_recall": doc_recall(q, ret),
                    "context_chars": len(ret.context),
                    "retrieval_ms": round(ret.latency_s * 1000, 1),
                }
            )
    return {"dense": dense and index.dense_enabled, "rows": rows, "summary": summarise_rows(rows, ["fact_recall", "context_chars"])}


def summarise_rows(rows: list[dict], metrics: list[str]) -> dict:
    out: dict = {}
    systems = sorted({r["system"] for r in rows}, key=lambda s: [r["system"] for r in rows].index(s))
    for s in systems:
        out[s] = {}
        for cat in CATEGORIES + ["all"]:
            rs = [r for r in rows if r["system"] == s and (cat == "all" or r["category"] == cat)]
            if not rs:
                continue
            out[s][cat] = {m: round(statistics.mean(r[m] for r in rs if r.get(m) is not None), 3) for m in metrics}
            out[s][cat]["n"] = len(rs)
    return out


@dataclass
class QueryResult:
    id: str
    category: str
    system: str
    mode: str
    question: str
    answer: str
    score: int | None
    judge: dict = field(default_factory=dict)
    fact_recall: float = 0.0
    doc_recall: float | None = None
    context_chars: int = 0
    citations: int = 0
    invalid_citations: int = 0
    retrieval_s: float = 0.0
    generation_s: float = 0.0
    latency_s: float = 0.0
    answer_cost_usd: float = 0.0
    judge_cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""


def judge(llm: LLM, q: dict, answer_text: str) -> tuple[dict, float]:
    out, rec = llm.generate_json(
        purpose=f"judge:{q['id']}",
        system=JUDGE_SYSTEM,
        user=f"Question: {q['question']}\n\nReference answer: {q['reference_answer']}\n\nAnswer to grade:\n{answer_text}",
        schema=JUDGE_SCHEMA,
        max_tokens=4000,
        effort="medium",
    )
    return out, rec.cost_usd


def full_eval(
    llm: LLM, index: Index, golden: list[dict], *, dense: bool = True, systems: list[str] | None = None, log=print
) -> dict:
    all_systems = _systems(index, dense)
    unknown = sorted(set(systems or []) - set(all_systems))
    if unknown:
        raise ValueError(f"unknown systems {unknown}; choose from {sorted(all_systems)}")
    systems = {k: v for k, v in all_systems.items() if systems is None or k in systems}
    results: list[QueryResult] = []
    for q in golden:
        for name, fn in systems.items():
            ret = fn(q["question"])
            res = QueryResult(
                id=q["id"],
                category=q["category"],
                system=name,
                mode=ret.mode,
                question=q["question"],
                answer="",
                score=None,
                fact_recall=round(fact_recall(q, ret.context), 3),
                doc_recall=doc_recall(q, ret),
                context_chars=len(ret.context),
                retrieval_s=ret.latency_s,
            )
            try:
                t0 = time.perf_counter()
                ans = answer(llm, q["question"], ret, purpose=f"answer:{name}:{q['id']}")
                rec = ans.record
                res.answer = ans.text
                res.citations, res.invalid_citations = len(ans.citations), len(ans.invalid_citations)
                # Cached calls report the latency measured when the call was first made.
                res.generation_s = rec.latency_s if rec.cached else round(time.perf_counter() - t0, 3)
                res.answer_cost_usd = rec.cost_usd
                res.input_tokens = rec.input_tokens + rec.cache_read_tokens + rec.cache_write_tokens
                res.output_tokens = rec.output_tokens
                res.latency_s = round(res.retrieval_s + res.generation_s, 3)
                verdict, jcost = judge(llm, q, ans.text)
                res.score, res.judge, res.judge_cost_usd = int(verdict["score"]), verdict, jcost
            except LLMError as exc:
                res.error = str(exc)
            results.append(res)
            log(f"{q['id']} {name:12s} {res.mode:10s} score={res.score} facts={res.fact_recall:.2f} "
                f"${res.answer_cost_usd:.4f} {res.latency_s:.1f}s (spent ${llm.budget.spent_usd:.2f})")
    rows = [asdict(r) for r in results]
    for r in rows:
        r["correct"] = (r["score"] or 0) / 2
    return {
        "model": llm.model,
        "dense": dense and index.dense_enabled,
        "settings": asdict(SETTINGS),
        "rows": rows,
        "summary": summarise_rows(rows, ["correct", "fact_recall", "answer_cost_usd", "latency_s", "input_tokens", "context_chars"]),
        "p50_latency_s": {s: statistics.median(r["latency_s"] for r in rows if r["system"] == s) for s in systems},
        "spend": {"answers": llm.spend("answer:"), "judge": llm.spend("judge:")},
    }


def markdown_table(summary: dict, metrics: list[tuple[str, str, str]]) -> str:
    """metrics: (key, header, format)."""
    head = "| system | category | n | " + " | ".join(h for _, h, _ in metrics) + " |"
    sep = "|" + "---|" * (3 + len(metrics))
    lines = [head, sep]
    for system, cats in summary.items():
        for cat, vals in cats.items():
            cells = [format(vals[k], f) if vals.get(k) is not None else "-" for k, _, f in metrics]
            lines.append(f"| {system} | {cat} | {vals['n']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
