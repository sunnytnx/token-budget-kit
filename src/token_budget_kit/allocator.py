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


class BudgetAllocator:
    """Allocate limited context tokens across prioritized prompt sections."""

    def __init__(
        self,
        max_tokens: int,
        reserve_output_tokens: int = 512,
        model: str = "gpt-4o",
    ) -> None:
        if max_tokens <= 0:
            raise BudgetError("max_tokens must be positive")
        if reserve_output_tokens < 0 or reserve_output_tokens >= max_tokens:
            raise BudgetError("reserve_output_tokens must be in [0, max_tokens)")
        self.max_tokens = max_tokens
        self.reserve_output_tokens = reserve_output_tokens
        self.model = model

    @property
    def available_input_tokens(self) -> int:
        return self.max_tokens - self.reserve_output_tokens

    def allocate(self, sections: Sequence[BudgetSection]) -> AllocationPlan:
        """Pack sections by descending priority while honoring min_tokens guarantees."""
        ordered = sorted(sections, key=lambda s: s.priority, reverse=True)
        remaining = self.available_input_tokens
        allocations: dict[str, SectionAllocation] = {}
        dropped: list[str] = []

        # Pass 1: reserve min_tokens for high-priority sections
        for sec in ordered:
            orig_tokens = estimate_tokens(sec.text, model=self.model)
            needed_min = min(sec.min_tokens, orig_tokens)
            if not sec.truncatable:
                needed_min = orig_tokens
            if needed_min > remaining:
                dropped.append(sec.name)
                continue
            allocations[sec.name] = SectionAllocation(
                name=sec.name,
                allocated_text=sec.text if needed_min == orig_tokens else "",
                original_tokens=orig_tokens,
                allocated_tokens=needed_min,
                truncated=needed_min < orig_tokens,
            )
            remaining -= needed_min

        # Pass 2: expand remaining capacities in priority order
        for sec in ordered:
            if sec.name not in allocations or not sec.truncatable:
                continue
            cur = allocations[sec.name]
            cap = cur.original_tokens if sec.max_tokens is None else min(cur.original_tokens, sec.max_tokens)
            extra_wanted = max(0, cap - cur.allocated_tokens)
            if extra_wanted == 0 or remaining == 0:
                target_tokens = cur.allocated_tokens
            else:
                grant = min(extra_wanted, remaining)
                remaining -= grant
                target_tokens = cur.allocated_tokens + grant

            if target_tokens >= cur.original_tokens:
                text = sec.text
                actual_tokens = cur.original_tokens
                truncated = False
            else:
                text = truncate_to_tokens(sec.text, target_tokens, model=self.model)
                actual_tokens = estimate_tokens(text, model=self.model)
                truncated = True
                # Reclaim any slack from word-boundary trimming
                if actual_tokens < target_tokens:
                    remaining += target_tokens - actual_tokens

            allocations[sec.name] = SectionAllocation(
                name=sec.name,
                allocated_text=text,
                original_tokens=cur.original_tokens,
                allocated_tokens=actual_tokens,
                truncated=truncated,
            )

        # Preserve caller order in output plan
        ordered_allocs = [allocations[s.name] for s in sections if s.name in allocations]
        return AllocationPlan(
            max_tokens=self.max_tokens,
            reserve_output_tokens=self.reserve_output_tokens,
            available_input_tokens=self.available_input_tokens,
            sections=ordered_allocs,
            dropped_sections=dropped,
        )
