"""Runnable quickstart showing token estimation, cost projection, and budget packing."""

from token_budget_kit import (
    BudgetAllocator,
    BudgetSection,
    estimate_cost,
    estimate_tokens,
    project_monthly_cost,
)


def main() -> None:
    prompt = "Design a fault-tolerant hybrid retrieval pipeline with BM25 and dense vectors."
    toks = estimate_tokens(prompt, model="gpt-4o-mini")
    cost = estimate_cost(input_tokens=toks, output_tokens=320, model="gpt-4o-mini")
    print(f"Tokens={toks}, single_call_usd={cost.total_usd}")


if __name__ == "__main__":
    main()
