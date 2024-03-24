"""Heuristic BPE-like token counting and USD inference cost calculations."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from .models import BudgetError, CostBreakdown
from .registry import get_model_spec

_TOKEN_CHUNK_RE = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff\u3040-\u30ff]|[^\s\w]|\s+"
)


def estimate_tokens(text: str, model: str = "gpt-4o") -> int:
    """Estimate token count using lexical splitting tailored to prose, code, and CJK."""
    if not text:
        return 0
    spec = get_model_spec(model)
    chunks = _TOKEN_CHUNK_RE.findall(text)
    total = 0.0
    for chunk in chunks:
        if chunk.isspace():
            # Whitespace merges into adjacent tokens unless long indentation
            if len(chunk) > 2:
                total += max(1.0, len(chunk) / 4.0)
            continue
        codepoint = ord(chunk[0])
        if 0x4E00 <= codepoint <= 0x9FFF or 0x3040 <= codepoint <= 0x30FF:
            total += 1.5
        elif chunk.isalnum():
            # Words under 6 chars generally map to 1 token; longer identifiers split
            total += max(1.0, len(chunk) / spec.chars_per_token)
        else:
            total += 1.0
    return max(1, math.ceil(total))


def chat_tokens(
    messages: Sequence[dict[str, str]],
    model: str = "gpt-4o",
    tokens_per_message: int = 4,
    reply_priming_tokens: int = 3,
) -> int:
    """Estimate total prompt tokens for a chat-completions message array."""
    if tokens_per_message < 0 or reply_priming_tokens < 0:
        raise BudgetError("message overhead constants cannot be negative")
    total = reply_priming_tokens
    for msg in messages:
        total += tokens_per_message
        total += estimate_tokens(msg.get("role", ""), model=model)
        total += estimate_tokens(msg.get("content", ""), model=model)
        if "name" in msg:
            total += estimate_tokens(msg["name"], model=model) + 1
    return total


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    model: str = "gpt-4o",
    cached_input_tokens: int = 0,
) -> CostBreakdown:
    """Compute USD cost breakdown for an inference request."""
    if input_tokens < 0 or output_tokens < 0 or cached_input_tokens < 0:
        raise BudgetError("token counts cannot be negative")
    if cached_input_tokens > input_tokens:
        raise BudgetError("cached_input_tokens cannot exceed input_tokens")

    spec = get_model_spec(model)
    billable_uncached = input_tokens - cached_input_tokens
    cached_rate = (
        spec.cached_input_per_1m_usd
        if spec.cached_input_per_1m_usd is not None
        else spec.input_per_1m_usd
    )
    input_usd = round((billable_uncached / 1_000_000) * spec.input_per_1m_usd, 8)
    cached_usd = round((cached_input_tokens / 1_000_000) * cached_rate, 8)
    output_usd = round((output_tokens / 1_000_000) * spec.output_per_1m_usd, 8)
    return CostBreakdown(
        model=spec.name,
        input_tokens=billable_uncached,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        input_usd=input_usd,
        cached_input_usd=cached_usd,
        output_usd=output_usd,
    )


def project_monthly_cost(
    requests_per_day: int,
    avg_input_tokens: int,
    avg_output_tokens: int,
    model: str = "gpt-4o",
    cache_hit_ratio: float = 0.0,
    days: int = 30,
) -> dict[str, float | int | str]:
    """Project monthly spend given traffic volume and prompt cache hit ratio."""
    if requests_per_day < 0 or days <= 0:
        raise BudgetError("requests_per_day must be >= 0 and days > 0")
    if not (0.0 <= cache_hit_ratio <= 1.0):
        raise BudgetError("cache_hit_ratio must be in [0.0, 1.0]")

    cached = int(round(avg_input_tokens * cache_hit_ratio))
    per_req = estimate_cost(
        input_tokens=avg_input_tokens,
        output_tokens=avg_output_tokens,
        model=model,
        cached_input_tokens=cached,
    )
    total_requests = requests_per_day * days
    return {
        "model": per_req.model,
        "total_requests": total_requests,
        "per_request_usd": per_req.total_usd,
        "monthly_usd": round(per_req.total_usd * total_requests, 4),
    }
