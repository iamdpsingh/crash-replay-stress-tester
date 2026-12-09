import json
import sys
from copy import deepcopy
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction

import pytest

from crash_replay_stress_tester.benchmark import compare, main
from crash_replay_stress_tester.boundary import digest

NOW = datetime(2026, 12, 5, tzinfo=UTC)


def dataset(sample, policy):
    row = deepcopy(sample["records"][0])
    row["source_id"] = "synthetic-benchmark"
    row["payload"]["instrument"] = "BENCH"
    for observation, price in zip(
        row["payload"]["closes"], ["200", "230", "180", "210"], strict=True
    ):
        observation["price"] = price
    row["payload_sha256"] = digest(row["payload"])
    sample["records"].append(row)
    policy["permitted_sources"].append(row["source_id"])
    sample["options"]["comparison"] = {
        "calendar_id": "synthetic",
        "benchmark": "BENCH",
        "benchmark_initial_cost_bps": "100",
        "sessions": [obs["date"] for obs in row["payload"]["closes"]],
    }
    return sample, policy


def test_separate_costs_and_relative_pnl_match_independent_fraction(sample, policy):
    result = compare(*dataset(sample, policy), "researcher", now=NOW)["data"]
    assert Decimal(result["portfolio"]["total_return"]) == Decimal(".08")
    benchmark = Fraction(99, 100) * Fraction(210, 200)
    assert Fraction(result["benchmark"]["total_return"]) == benchmark - 1
    expected = Fraction(108, 100) / benchmark - 1
    error = abs(Fraction(result["relative_path"][-1]["portfolio_to_benchmark_return"]) - expected)
    assert error < Fraction(1, 10**56)
    assert Decimal(result["total_return_difference"]) == Decimal(".0405")


def test_shared_missing_session_detected_and_no_partial_output(sample, policy):
    sample, policy = dataset(sample, policy)
    for row in sample["records"]:
        row["payload"]["closes"].pop(1)
        row["payload_sha256"] = digest(row["payload"])
    with pytest.raises(ValueError, match="calendar"):
        compare(sample, policy, "researcher", now=NOW)


def test_cli_resolves_benchmark_rights_before_comparison(
    sample, policy, tmp_path, monkeypatch, capsys
):
    sample, policy = dataset(sample, policy)
    raw, permit = tmp_path / "raw.json", tmp_path / "permit.json"
    raw.write_text(json.dumps(sample))
    permit.write_text(json.dumps(policy))
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--file", str(raw), "--policy", str(permit), "--principal", "researcher"],
    )
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["schema_version"] == "stress-benchmark-v1"
    policy["permitted_sources"].pop()
    permit.write_text(json.dumps(policy))
    assert main() == 2
    assert capsys.readouterr().out == ""
