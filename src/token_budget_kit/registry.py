"""Registry of common LLM context windows and per-million token pricing."""

from __future__ import annotations

from .models import BudgetError, ModelSpec

MODEL_CATALOG: dict[str, ModelSpec] = {
    "gpt-4o": ModelSpec(
        name="gpt-4o",
        context_window=128_000,
        max_output_tokens=16_384,
        input_per_1m_usd=2.50,
        output_per_1m_usd=10.00,
        cached_input_per_1m_usd=1.25,
    ),
    "gpt-4o-mini": ModelSpec(
        name="gpt-4o-mini",
        context_window=128_000,
        max_output_tokens=16_384,
        input_per_1m_usd=0.15,
        output_per_1m_usd=0.60,
        cached_input_per_1m_usd=0.075,
    ),
    "claude-3-5-sonnet": ModelSpec(
        name="claude-3-5-sonnet",
        context_window=200_000,
        max_output_tokens=8_192,
        input_per_1m_usd=3.00,
        output_per_1m_usd=15.00,
        cached_input_per_1m_usd=0.30,
    ),
    "claude-3-haiku": ModelSpec(
        name="claude-3-haiku",
        context_window=200_000,
        max_output_tokens=4_096,
        input_per_1m_usd=0.25,
        output_per_1m_usd=1.25,
        cached_input_per_1m_usd=0.03,
    ),
    "llama-3.1-70b": ModelSpec(
        name="llama-3.1-70b",
        context_window=128_000,
        max_output_tokens=8_192,
        input_per_1m_usd=0.59,
        output_per_1m_usd=0.79,
    ),
}

_ALIASES: dict[str, str] = {
    "gpt4o": "gpt-4o",
    "gpt4o-mini": "gpt-4o-mini",
    "sonnet": "claude-3-5-sonnet",
    "haiku": "claude-3-haiku",
    "llama3-70b": "llama-3.1-70b",
}


def register_model(spec: ModelSpec) -> None:
    """Register or override a model specification in the catalog."""
    MODEL_CATALOG[spec.name] = spec


def get_model_spec(model: str) -> ModelSpec:
    """Look up a ModelSpec by exact name or normalized alias."""
    key = model.strip().lower()
    canonical = _ALIASES.get(key, key)
    if canonical not in MODEL_CATALOG:
        known = ", ".join(sorted(MODEL_CATALOG))
        raise BudgetError(f"Unknown model '{model}'. Known models: {known}")
    return MODEL_CATALOG[canonical]
