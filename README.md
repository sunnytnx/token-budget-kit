# token-budget-kit

Lightweight, zero-dependency Python toolkit for estimating LLM token counts, allocating context-window budgets across prompt sections, and projecting multi-model inference costs.

## Features

- **Heuristic Token Estimator**: Fast BPE-inspired token estimation for prose, JSON, code, and CJK text without heavy tokenizer downloads.
- **Model Pricing & Context Registry**: Built-in specs for OpenAI, Anthropic, and open-weight model families with custom model overrides.
- **Priority Context Allocator**: Deterministic greedy + proportional context-window packing that preserves high-priority system/query blocks while trimming overflow sections.
- **Cost & Spend Projector**: Estimate single-request and monthly batch costs including cached-input discounts.

## Installation

```bash
pip install -e .
```

## Quick Example

```python
from token_budget_kit import BudgetAllocator, BudgetSection, estimate_cost, estimate_tokens

tokens = estimate_tokens("Explain Reciprocal Rank Fusion in two sentences.", model="gpt-4o-mini")
cost = estimate_cost(input_tokens=tokens, output_tokens=180, model="gpt-4o-mini")

allocator = BudgetAllocator(max_tokens=4096, reserve_output_tokens=512)
plan = allocator.allocate([
    BudgetSection(name="system", text="You are a concise AI engineer.", priority=10, min_tokens=10),
    BudgetSection(name="context", text="RAG context ... " * 200, priority=5),
    BudgetSection(name="query", text="Summarize retrieval metrics.", priority=9, min_tokens=8),
])
print(plan.total_allocated, cost.total_usd)
```
## CLI Usage

```bash
token-budget-kit count --model gpt-4o "Hello world"
token-budget-kit cost --model claude-3-5-sonnet --input-tokens 12000 --output-tokens 800
```

## Running Tests

```bash
pytest -v
ruff check src tests
```
