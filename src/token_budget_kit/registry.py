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
}

