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


