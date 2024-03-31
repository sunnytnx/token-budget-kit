"""Priority-aware context window budget allocator and text truncation utilities."""

from __future__ import annotations

from collections.abc import Sequence

from .estimator import estimate_tokens
from .models import AllocationPlan, BudgetError, BudgetSection, SectionAllocation


def truncate_to_tokens(text: str, max_tokens: int, model: str = "gpt-4o") -> str:
    """Trim text cleanly at word boundaries to fit within max_tokens."""
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text, model=model) <= max_tokens:
        return text


