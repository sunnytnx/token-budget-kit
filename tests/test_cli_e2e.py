import json
import subprocess
import sys

from token_budget_kit.cli import main


def test_cli_count_cost_and_models(capsys) -> None:
    assert main(["count", "hello vector search", "--model", "gpt-4o-mini"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["estimated_tokens"] >= 3

    assert main(["cost", "--input-tokens", "1000", "--output-tokens", "500", "--model", "gpt-4o"]) == 0
    cost = json.loads(capsys.readouterr().out)
    assert cost["total_usd"] > 0

    assert main(["models"]) == 0
    models = json.loads(capsys.readouterr().out)
    assert "gpt-4o" in models


def test_quickstart_example_executes() -> None:
    proc = subprocess.run([sys.executable, "examples/quickstart.py"], text=True, capture_output=True)
    assert proc.returncode == 0
    assert "Monthly projection" in proc.stdout
