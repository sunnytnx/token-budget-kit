import pytest

from token_budget_kit.allocator import BudgetAllocator, truncate_to_tokens
from token_budget_kit.estimator import estimate_tokens
from token_budget_kit.models import BudgetError, BudgetSection


def test_truncate_to_tokens_respects_budget() -> None:
    long_text = "word " * 100
    trimmed = truncate_to_tokens(long_text, max_tokens=20)
    assert trimmed.endswith("...")
    assert estimate_tokens(trimmed) <= 20


def test_allocator_preserves_high_priority_and_drops_overflow() -> None:
    alloc = BudgetAllocator(max_tokens=120, reserve_output_tokens=40)
    plan = alloc.allocate([
        BudgetSection(
            "system", "Follow grounding rules strictly.", priority=10, min_tokens=4, truncatable=False
        ),
        BudgetSection("history", "Old chat turn " * 50, priority=2),
        BudgetSection("query", "Explain vector indexing.", priority=9, min_tokens=3, truncatable=False),
    ])
    assert plan.total_allocated <= 80
    by_name = {s.name: s for s in plan.sections}
    assert not by_name["system"].truncated
    assert not by_name["query"].truncated
    assert by_name["history"].truncated


def test_allocator_drops_unfit_non_truncatable_section() -> None:
    alloc = BudgetAllocator(max_tokens=60, reserve_output_tokens=40)
    plan = alloc.allocate([
        BudgetSection("huge_fixed", "token " * 100, priority=1, truncatable=False),
        BudgetSection("query", "Hi", priority=10),
    ])
    assert "huge_fixed" in plan.dropped_sections
    with pytest.raises(BudgetError):
        BudgetAllocator(max_tokens=50, reserve_output_tokens=50)
