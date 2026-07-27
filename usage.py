"""Token accounting per photo.

Every Claude call already reports what it cost; the adapters were throwing that
away, so there was no way to answer "what does one photo cost". This collects
it per session and writes one line per photo to a JSONL file, which is enough
to spot a prompt change that doubled the bill without reading any logs.

Pure bookkeeping: no SDK types, no I/O beyond the append, so it unit-tests
without a network call.
"""
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# USD per million tokens. Sonnet 5 carries introductory pricing through
# 2026-08-31 ($2/$10); after that it returns to $3/$15, so these numbers are a
# floor, not a promise. Cache reads bill at ~0.1x input, writes at ~1.25x.
PRICES: dict[str, dict[str, float]] = {
    "claude-sonnet-5": {"input": 2.00, "output": 10.00},
    "claude-opus-5": {"input": 5.00, "output": 25.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    # OpenRouter model ids are `vendor/model`, and it passes provider rates
    # through without a per-token markup (its fee sits on credit purchases),
    # so the same numbers apply. Verify against the provider's own page before
    # pricing anything off these: published rates move without notice.
    "anthropic/claude-sonnet-5": {"input": 2.00, "output": 10.00},
    "anthropic/claude-haiku-4.5": {"input": 1.00, "output": 5.00},
    "google/gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
    "google/gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "google/gemini-3.6-flash": {"input": 1.50, "output": 7.50},
    "openai/gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    "openai/gpt-5.4-nano": {"input": 0.20, "output": 1.25},
}
FALLBACK_PRICE = {"input": 3.00, "output": 15.00}

CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25


@dataclass(frozen=True)
class Call:
    """One request to the model, and what it consumed."""

    label: str                  # "vision" | "recipe" | "adjust"
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read + self.cache_write

    @property
    def cost_usd(self) -> float:
        price = PRICES.get(self.model, FALLBACK_PRICE)
        billable_input = (
            self.input_tokens
            + self.cache_read * CACHE_READ_MULTIPLIER
            + self.cache_write * CACHE_WRITE_MULTIPLIER
        )
        return (billable_input * price["input"]
                + self.output_tokens * price["output"]) / 1_000_000

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


def _field(usage, *names: str) -> int:
    """Read the first present attribute, tolerating SDK and fixture shapes."""
    for name in names:
        value = getattr(usage, name, None)
        if isinstance(value, (int, float)):
            return int(value)
    return 0


@dataclass
class UsageLog:
    """What one photo cost, call by call."""

    calls: list[Call] = field(default_factory=list)

    def record(self, label: str, model: str, usage) -> Call | None:
        """Log one response's usage. A response without usage is skipped."""
        if usage is None:
            return None

        # OpenAI-compatible endpoints name the same two counters differently,
        # and their `prompt_tokens` already *includes* whatever was served from
        # cache — unlike Anthropic, where cache reads are reported apart. So no
        # cache field is read for that shape: adding one would bill it twice.
        call = Call(
            label=label,
            model=model,
            input_tokens=_field(usage, "input_tokens", "prompt_tokens"),
            output_tokens=_field(usage, "output_tokens", "completion_tokens"),
            cache_read=_field(usage, "cache_read_input_tokens"),
            cache_write=_field(usage, "cache_creation_input_tokens"),
        )
        self.calls.append(call)
        return call

    @property
    def total_tokens(self) -> int:
        return sum(call.total_tokens for call in self.calls)

    @property
    def input_tokens(self) -> int:
        return sum(call.input_tokens + call.cache_read + call.cache_write
                   for call in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(call.output_tokens for call in self.calls)

    @property
    def cost_usd(self) -> float:
        return sum(call.cost_usd for call in self.calls)

    def by_label(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for call in self.calls:
            totals[call.label] = totals.get(call.label, 0) + call.total_tokens
        return totals

    def summary(self) -> str:
        """One line per photo, for the chat and the log.

        Deliberately ASCII: this string is also logged, and a Windows console
        running cp1252 raises UnicodeEncodeError on characters like the
        approximation sign.
        """
        if not self.calls:
            return "sin llamadas registradas"
        parts = ", ".join(f"{label} {tokens:,}" for label, tokens in self.by_label().items())
        return (f"~{self.total_tokens:,} tokens "
                f"({self.input_tokens:,} in / {self.output_tokens:,} out) "
                f"~US${self.cost_usd:.4f}\n{parts}")

    def as_dict(self, **extra) -> dict:
        return {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "calls": [call.as_dict() for call in self.calls],
            "total_tokens": self.total_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            **extra,
        }

    def persist(self, path: Path | str | None = None, **extra) -> None:
        """Append one JSON line. Never raises: accounting must not break an edit."""
        if not self.calls:
            return

        target = Path(path) if path else default_log_path()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(self.as_dict(**extra), ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.warning("could not write usage log: %s", exc)


def default_log_path() -> Path:
    return Path(os.environ.get("OUTPUT_DIR", "outputs")) / "usage.jsonl"
