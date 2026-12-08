"""Sliding-window token & cost budget guard for LLM API workloads."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class UsageEvent:
    timestamp: float
    input_tokens: int
    output_tokens: int
    cost_usd: float


class BudgetExceededError(RuntimeError):
    """Raised when a request would exceed the configured sliding window budget."""


class TokenBudgetGuard:
    def __init__(self, max_tokens: int, max_usd: float, window_seconds: float = 3600.0) -> None:
        self.max_tokens = max_tokens
        self.max_usd = max_usd
        self.window_seconds = window_seconds
        self._events: deque[UsageEvent] = deque()

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._events and self._events[0].timestamp < cutoff:
            self._events.popleft()

    def current_usage(self) -> tuple[int, float]:
        self._evict_expired(time.monotonic())
        total_tok = sum(e.input_tokens + e.output_tokens for e in self._events)
        total_cost = round(sum(e.cost_usd for e in self._events), 6)
        return total_tok, total_cost

    def record(self, input_tokens: int, output_tokens: int, price_in_per_1m: float, price_out_per_1m: float) -> UsageEvent:
        now = time.monotonic()
        self._evict_expired(now)
        cost = (input_tokens * price_in_per_1m + output_tokens * price_out_per_1m) / 1_000_000.0
        cur_tok, cur_usd = self.current_usage()
        if cur_tok + input_tokens + output_tokens > self.max_tokens or cur_usd + cost > self.max_usd:
            raise BudgetExceededError(f"Window limit reached: tokens={cur_tok}, usd={cur_usd:.4f}")
        ev = UsageEvent(now, input_tokens, output_tokens, cost)
        self._events.append(ev)
        return ev
