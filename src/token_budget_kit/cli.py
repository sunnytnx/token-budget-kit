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

    cost_p = sub.add_parser("cost", help="Calculate USD cost for token counts")
    cost_p.add_argument("--model", default="gpt-4o", help="Model name or alias")
    cost_p.add_argument("--input-tokens", type=int, required=True)
    cost_p.add_argument("--output-tokens", type=int, required=True)
    cost_p.add_argument("--cached-tokens", type=int, default=0)

    sub.add_parser("models", help="List supported models and pricing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "count":
        tokens = estimate_tokens(args.text, model=args.model)
        print(json.dumps({"model": args.model, "estimated_tokens": tokens}))
        return 0
    if args.command == "cost":
        breakdown = estimate_cost(
            input_tokens=args.input_tokens,
            output_tokens=args.output_tokens,
            model=args.model,
            cached_input_tokens=args.cached_tokens,
        )
        print(json.dumps(breakdown.to_dict()))
        return 0
    if args.command == "models":
        payload = {
            name: {
                "context_window": spec.context_window,
                "input_per_1m_usd": spec.input_per_1m_usd,
                "output_per_1m_usd": spec.output_per_1m_usd,
            }
            for name, spec in sorted(MODEL_CATALOG.items())
        }
        print(json.dumps(payload, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
