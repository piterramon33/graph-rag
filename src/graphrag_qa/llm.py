"""One interface for every model call: spending cap, disk cache, usage ledger.

`AnthropicLLM` talks to Claude. `FakeLLM` returns scripted answers so the whole pipeline runs in
tests and CI without a key. Every paid call goes through `Budget.reserve` first, which refuses the
call if its worst case (all `max_tokens` used) would push spend past the cap.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import CACHE_DIR, MODEL, PRICES


class BudgetExceeded(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


@dataclass
class CallRecord:
    purpose: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    cached: bool = False
    stop_reason: str = ""


def price_usage(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
    p = PRICES.get(model, PRICES["claude-opus-5-5"])
    return (
        input_tokens * p["input"]
        + cache_write * p["input"] * 1.25
        + cache_read * p["input"] * 0.10
        + output_tokens * p["output"]
    ) / 1_000_000


@dataclass
class Budget:
    """Hard cap on new spend in this process. Cached calls cost nothing."""

    cap_usd: float
    spent_usd: float = 0.0

    def worst_case(self, model: str, prompt_chars: int, max_tokens: int) -> float:
        # ~3 characters per token is a deliberately high token estimate for English prose.
        return price_usage(model, prompt_chars // 3 + 200, max_tokens)

    def reserve(self, model: str, prompt_chars: int, max_tokens: int) -> None:
        worst = self.worst_case(model, prompt_chars, max_tokens)
        if self.spent_usd + worst > self.cap_usd:
            raise BudgetExceeded(
                f"next call could cost up to ${worst:.3f}; spent ${self.spent_usd:.3f} of the ${self.cap_usd:.2f} cap"
            )

    def charge(self, cost: float) -> None:
        self.spent_usd += cost


@dataclass
class LLM:
    """Base class: caching, budgeting and the ledger. Subclasses implement `_call`."""

    budget: Budget = field(default_factory=lambda: Budget(cap_usd=0.0))
    model: str = MODEL
    cache_dir: Path | None = CACHE_DIR / "llm"
    ledger: list[CallRecord] = field(default_factory=list)

    def _key(self, payload: dict) -> str:
        blob = json.dumps({"model": self.model, **payload}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def generate(
        self,
        *,
        purpose: str,
        system: str,
        user: str,
        max_tokens: int,
        effort: str = "medium",
        schema: dict | None = None,
    ) -> tuple[str, CallRecord]:
        payload = {"system": system, "user": user, "max_tokens": max_tokens, "effort": effort, "schema": schema}
        key = self._key(payload)
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            hit = json.loads(path.read_text(encoding="utf-8"))
            rec = CallRecord(**{**hit["record"], "purpose": purpose, "cached": True})
            self.ledger.append(rec)
            return hit["text"], rec

        self.budget.reserve(self.model, len(system) + len(user) + len(json.dumps(schema or {})), max_tokens)
        start = time.perf_counter()
        text, rec = self._call(purpose=purpose, system=system, user=user, max_tokens=max_tokens, effort=effort, schema=schema)
        rec.latency_s = round(time.perf_counter() - start, 3)
        self.budget.charge(rec.cost_usd)
        self.ledger.append(rec)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": text, "record": asdict(rec)}, ensure_ascii=False), encoding="utf-8")
        return text, rec

    def generate_json(self, *, schema: dict, **kw: Any) -> tuple[dict, CallRecord]:
        text, rec = self.generate(schema=schema, **kw)
        try:
            return json.loads(text), rec
        except json.JSONDecodeError as exc:  # pragma: no cover - structured outputs make this rare
            raise LLMError(f"{kw.get('purpose')}: reply was not JSON: {text[:200]!r}") from exc

    def _call(self, **kw: Any) -> tuple[str, CallRecord]:  # pragma: no cover - abstract
        raise NotImplementedError

    def spend(self, purpose_prefix: str = "") -> dict:
        recs = [r for r in self.ledger if r.purpose.startswith(purpose_prefix)]
        return {
            "calls": len(recs),
            "cached_calls": sum(r.cached for r in recs),
            "input_tokens": sum(r.input_tokens + r.cache_read_tokens + r.cache_write_tokens for r in recs),
            "output_tokens": sum(r.output_tokens for r in recs),
            "cost_usd": round(sum(r.cost_usd for r in recs), 4),
        }


class AnthropicLLM(LLM):
    """Claude via the official SDK, with server-side refusal fallback opted in."""

    def __init__(self, budget: Budget, model: str = MODEL, cache_dir: Path | None = CACHE_DIR / "llm"):
        super().__init__(budget=budget, model=model, cache_dir=cache_dir)
        import anthropic  # optional dependency

        self._anthropic = anthropic
        # Slow, flaky networks: let the SDK retry instead of hand-rolled loops.
        self.client = anthropic.Anthropic(max_retries=6, timeout=300.0)
        self.fallbacks = os.environ.get("GRAPHRAG_FALLBACKS", "default") != "off"

    def _call(self, *, purpose: str, system: str, user: str, max_tokens: int, effort: str, schema: dict | None):
        output_config: dict[str, Any] = {"effort": effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config=output_config,
        )
        if self.fallbacks:
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            resp = self.client.messages.create(**kwargs)

        u = resp.usage
        served_by = getattr(resp, "model", self.model) or self.model
        rec = CallRecord(
            purpose=purpose,
            model=served_by,
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
            stop_reason=resp.stop_reason or "",
        )
        rec.cost_usd = round(
            price_usage(served_by, rec.input_tokens, rec.output_tokens, rec.cache_read_tokens, rec.cache_write_tokens), 6
        )
        if resp.stop_reason != "end_turn":
            # Charge what was spent even though the output is unusable.
            self.budget.charge(rec.cost_usd)
            self.ledger.append(rec)
            raise LLMError(f"{purpose}: stop_reason={resp.stop_reason}")
        texts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
        if not texts:
            raise LLMError(f"{purpose}: no text block in reply")
        return texts[-1], rec


class FakeLLM(LLM):
    """Deterministic stand-in. `responder(purpose, system, user, schema)` returns the reply text."""

    def __init__(self, responder: Callable[[str, str, str, dict | None], str], cache_dir: Path | None = None):
        super().__init__(budget=Budget(cap_usd=1e9), model="fake", cache_dir=cache_dir)
        self.responder = responder

    def _call(self, *, purpose: str, system: str, user: str, max_tokens: int, effort: str, schema: dict | None):
        text = self.responder(purpose, system, user, schema)
        return text, CallRecord(purpose=purpose, model="fake", input_tokens=len(user) // 4, output_tokens=len(text) // 4)
