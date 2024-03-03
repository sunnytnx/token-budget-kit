"""Core data models and exceptions for token budgeting and cost calculation."""

from __future__ import annotations

from dataclasses import dataclass, field


class BudgetError(ValueError):
    """Raised when token budgets, sections, or model specs are invalid."""


@dataclass(frozen=True)
class ModelSpec:
    """Token limits and USD per-1M token pricing for a language model."""

    name: str
    context_window: int
    max_output_tokens: int
    input_per_1m_usd: float
    output_per_1m_usd: float
    cached_input_per_1m_usd: float | None = None
    chars_per_token: float = 4.0

    def __post_init__(self) -> None:
        if self.context_window <= 0:
            raise BudgetError("context_window must be positive")
        if self.max_output_tokens <= 0:
            raise BudgetError("max_output_tokens must be positive")
        if self.input_per_1m_usd < 0 or self.output_per_1m_usd < 0:
            raise BudgetError("pricing values cannot be negative")


@dataclass(frozen=True)
class CostBreakdown:
    """Itemized USD cost calculation for a single inference call."""

    model: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    input_usd: float
    cached_input_usd: float
    output_usd: float

    @property
    def total_usd(self) -> float:
        return round(self.input_usd + self.cached_input_usd + self.output_usd, 8)

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "input_usd": self.input_usd,
            "cached_input_usd": self.cached_input_usd,
            "output_usd": self.output_usd,
            "total_usd": self.total_usd,
        }


