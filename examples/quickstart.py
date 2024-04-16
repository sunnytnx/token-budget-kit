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

    allocator = BudgetAllocator(max_tokens=180, reserve_output_tokens=60, model="gpt-4o")
    plan = allocator.allocate([
        BudgetSection("system", "You are an expert AI systems architect.", priority=10, min_tokens=5),
        BudgetSection("docs", "Chunk detail about reciprocal rank fusion. " * 25, priority=4),
        BudgetSection("question", "How does RRF combine sparse and dense scores?", priority=9, min_tokens=5),
    ])
    print("Allocated:", [(s.name, s.allocated_tokens, s.truncated) for s in plan.sections])
    proj = project_monthly_cost(2500, 1800, 350, model="claude-3-5-sonnet", cache_hit_ratio=0.4)
    print("Monthly projection:", proj)


if __name__ == "__main__":
    main()
