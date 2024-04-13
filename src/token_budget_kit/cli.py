"""Command-line interface for token counting and LLM cost estimation."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .estimator import estimate_cost, estimate_tokens
from .registry import MODEL_CATALOG


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="token-budget-kit", description="LLM token & cost CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    count_p = sub.add_parser("count", help="Estimate token count for input text")
    count_p.add_argument("text", help="Input string to tokenize")
    count_p.add_argument("--model", default="gpt-4o", help="Model name or alias")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "count":
        tokens = estimate_tokens(args.text, model=args.model)
        print(json.dumps({"model": args.model, "estimated_tokens": tokens}))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
