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


