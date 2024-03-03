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


