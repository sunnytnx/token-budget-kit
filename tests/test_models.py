import pytest

from token_budget_kit.models import BudgetError, BudgetSection, CostBreakdown, ModelSpec
from token_budget_kit.registry import get_model_spec, register_model


def test_model_spec_validation() -> None:
    with pytest.raises(BudgetError):
        ModelSpec("bad", context_window=0, max_output_tokens=100, input_per_1m_usd=1.0, output_per_1m_usd=1.0)
    with pytest.raises(BudgetError):
        ModelSpec("bad", 1000, 100, -1.0, 1.0)


def test_cost_breakdown_total() -> None:
    cb = CostBreakdown("gpt-4o", 1000, 500, 200, 0.0025, 0.000625, 0.002)
    assert cb.total_usd == pytest.approx(0.005125)
    assert cb.to_dict()["model"] == "gpt-4o"


def test_registry_aliases_and_custom_registration() -> None:
    spec = get_model_spec("sonnet")
    assert spec.name == "claude-3-5-sonnet"
    custom = ModelSpec("local-qwen-32b", 32768, 4096, 0.0, 0.0)
    register_model(custom)
    assert get_model_spec("local-qwen-32b").context_window == 32768


def test_budget_section_validation() -> None:
    with pytest.raises(BudgetError):
        BudgetSection(name="  ", text="abc")
    with pytest.raises(BudgetError):
        BudgetSection(name="rag", text="abc", min_tokens=20, max_tokens=10)
