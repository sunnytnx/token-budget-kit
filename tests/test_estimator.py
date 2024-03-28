import pytest

from token_budget_kit.estimator import chat_tokens, estimate_cost, estimate_tokens, project_monthly_cost
from token_budget_kit.models import BudgetError


def test_estimate_tokens_empty_and_prose() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("Hello world") >= 2
    assert estimate_tokens("supercalifragilisticexpialidocious") >= 4


def test_estimate_tokens_cjk_and_code() -> None:
    cjk = estimate_tokens("你好世界")
    code = estimate_tokens("def calculate_reciprocal_rank(score: float) -> float:")
    assert cjk >= 4
    assert code >= 8


def test_chat_tokens_includes_message_overhead() -> None:
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Summarize RAG."},
    ]
    total = chat_tokens(msgs)
    assert total > estimate_tokens("Be brief.") + estimate_tokens("Summarize RAG.")


def test_estimate_cost_with_cached_tokens() -> None:
    cost = estimate_cost(
        input_tokens=100_000, output_tokens=10_000, model="gpt-4o", cached_input_tokens=40_000
    )
    assert cost.input_tokens == 60_000
    assert cost.cached_input_tokens == 40_000
    assert cost.total_usd == pytest.approx(0.3)


def test_estimate_cost_validation_and_monthly_projection() -> None:
    with pytest.raises(BudgetError):
        estimate_cost(100, 10, cached_input_tokens=200)
    proj = project_monthly_cost(1000, 2000, 500, model="gpt-4o-mini", cache_hit_ratio=0.5, days=30)
    assert proj["total_requests"] == 30_000
    assert proj["monthly_usd"] > 0
