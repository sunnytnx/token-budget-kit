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
    words = text.split(" ")
    low, high = 0, len(words)
    best = ""
    while low <= high:
        mid = (low + high) // 2
        candidate = " ".join(words[:mid]).rstrip()
        if candidate and estimate_tokens(candidate + "...", model=model) <= max_tokens:
            best = candidate + "..."
            low = mid + 1
        elif mid == 0:
            break
        else:
            high = mid - 1
    if best:
        return best
    # Fallback character slice for single unbroken long token
    char_limit = max(1, max_tokens * 3)
    return text[:char_limit]


