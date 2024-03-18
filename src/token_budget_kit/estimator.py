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


