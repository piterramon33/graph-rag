"""Answer generation (same model and prompt for every system), citation checks, and an offline answerer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLM, CallRecord
from .retrieval import Retrieved

ANSWER_SYSTEM = """You answer questions about a document collection using only the context provided. The context may
contain source passages, knowledge-graph facts (entities, relationships, paths) or community reports.
- Cite the chunk ids that support each claim in square brackets, e.g. [drug-velorin#1]. Cite only ids that appear in the context.
- If the context does not contain enough information for part of the question, say what is missing instead of guessing.
- Answer first in one or two sentences, then give the supporting details. Keep it under 250 words."""

CITATION = re.compile(r"\[([a-z0-9-]+#\d+)(?:\s*,\s*[a-z0-9-]+#\d+)*\]")
CITE_ID = re.compile(r"[a-z0-9-]+#\d+")


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    record: CallRecord | None = None


def parse_citations(text: str) -> list[str]:
    ids: list[str] = []
    for m in CITATION.finditer(text):
        for cid in CITE_ID.findall(m.group(0)):
            if cid not in ids:
                ids.append(cid)
    return ids


def answer(llm: LLM, question: str, ret: Retrieved, purpose: str = "answer") -> Answer:
    text, rec = llm.generate(
        purpose=purpose,
        system=ANSWER_SYSTEM,
        user=f"Question: {question}\n\nContext:\n{ret.context}",
        max_tokens=6000,
        effort="medium",
    )
    cites = parse_citations(text)
    allowed = set(re.findall(r"[a-z0-9-]+#\d+", ret.context))
    return Answer(text=text.strip(), citations=cites, invalid_citations=[c for c in cites if c not in allowed], record=rec)


def offline_answer(ret: Retrieved, max_lines: int = 12) -> Answer:
    """No model: show the strongest evidence lines so the CLI and UI work without a key."""
    lines = [ln for ln in ret.context.splitlines() if ln.startswith("- ")][:max_lines]
    if not lines:
        lines = ret.context.splitlines()[:max_lines]
    text = "(offline mode: no model call; top evidence from the retrieved context)\n" + "\n".join(lines)
    return Answer(text=text, citations=parse_citations(text))
