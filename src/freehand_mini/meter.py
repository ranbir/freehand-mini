"""Per-turn resource telemetry meter (tokens, prompt cache hit rate, cost, latency)."""

from __future__ import annotations

from dataclasses import dataclass, field
import time


# Approximate list prices per 1M tokens (USD) for transparent local cost estimation.
# Users can override via pricing_overrides when constructing Meter.
DEFAULT_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    # model_prefix: (input_per_1m, cached_input_per_1m, output_per_1m)
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "claude-3-5-sonnet": (3.00, 0.30, 15.00),
    "claude-3-5-haiku": (0.80, 0.08, 4.00),
    "gemini/gemini-2.5-pro": (1.25, 0.3125, 10.00),
    "gemini/gemini-2.5-flash": (0.15, 0.0375, 0.60),
    "mock": (1.00, 0.10, 4.00),
}


@dataclass
class TurnUsage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Meter:
    """Tracks cumulative turns, token/cache usage, estimated API cost, and wall time."""

    model: str
    pricing_overrides: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    start_time: float = field(default_factory=time.monotonic)
    turns: int = 0
    total_input_tokens: int = 0
    total_cached_tokens: int = 0
    total_output_tokens: int = 0
    last_context_tokens: int = 0
    last_cached_tokens: int = 0
    total_cost_usd: float = 0.0

    def _resolve_pricing(self) -> tuple[float, float, float]:
        table = {**DEFAULT_PRICING_PER_1M, **self.pricing_overrides}
        lowered = self.model.lower()
        for prefix, rates in table.items():
            if lowered.startswith(prefix.lower()) or prefix.lower() in lowered:
                return rates
        return (2.00, 0.50, 8.00)

    def record_turn(self, usage: TurnUsage) -> str:
        """Records one model turn and returns the compact status line for the model."""
        self.turns += 1
        uncached_in = max(0, usage.input_tokens - usage.cached_input_tokens)
        self.total_input_tokens += usage.input_tokens
        self.total_cached_tokens += usage.cached_input_tokens
        self.total_output_tokens += usage.output_tokens
        self.last_context_tokens = usage.input_tokens
        self.last_cached_tokens = usage.cached_input_tokens

        in_rate, cached_rate, out_rate = self._resolve_pricing()
        turn_cost = (
            (uncached_in / 1_000_000) * in_rate
            + (usage.cached_input_tokens / 1_000_000) * cached_rate
            + (usage.output_tokens / 1_000_000) * out_rate
        )
        self.total_cost_usd += turn_cost
        return self.format_line()

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_time

    def format_line(self) -> str:
        cache_pct = (
            (100.0 * self.last_cached_tokens / self.last_context_tokens)
            if self.last_context_tokens > 0
            else 0.0
        )
        return (
            f"[meter] turn={self.turns} | "
            f"ctx={self.last_context_tokens:,} tok ({cache_pct:.0f}% cached) | "
            f"cost=${self.total_cost_usd:.4f} | "
            f"elapsed={self.elapsed_seconds:.1f}s"
        )

    def summary(self) -> dict[str, float | int]:
        return {
            "turns": self.turns,
            "total_input_tokens": self.total_input_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }
