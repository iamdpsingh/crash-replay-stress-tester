import copy
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from av_crash_replay_stress_tester.boundary import digest, execute


def calculate(sample, policy):
    for record in sample["records"]:
        record["payload_sha256"] = digest(record["payload"])
    return execute(sample, policy, "researcher", now=datetime(2026, 12, 5, 12, tzinfo=UTC))["data"]


def test_independent_drawdown_and_recovery(sample, policy):
    d = calculate(sample, policy)
    assert Decimal(d["total_return"]) == Decimal("0.08")
    assert Decimal(d["worst_drawdown"]) == Decimal("-0.25")
    assert Decimal(d["final_drawdown"]) == Decimal("-0.10")
    assert d["peak_date"] == "2026-01-02" and d["trough_date"] == "2026-01-03"
    assert d["recovery_status"] == "unobserved"
    sample["records"][0]["payload"]["closes"].append({"date": "2026-01-05", "price": "121"})
    d = calculate(sample, policy)
    assert Decimal(d["total_return"]) == Decimal("0.21")
    assert Decimal(d["worst_drawdown"]) == Decimal("-0.25")
    assert Decimal(d["final_drawdown"]) == 0
    assert d["recovery_date"] == "2026-01-05"


def test_weighted_buyhold_not_daily_rebalance(sample, policy):
    extra = copy.deepcopy(sample["records"][0])
    extra["source_id"] = "other"
    for c, p in zip(extra["payload"]["closes"], ["100", "100", "100", "100"], strict=True):
        c["price"] = p
    extra["payload"]["instrument"] = "CASH_PROXY"
    sample["records"].append(extra)
    policy["permitted_sources"].append("other")
    sample["options"]["weights"] = {"PORTFOLIO": "0.6", "CASH_PROXY": "0.4"}
    d = calculate(sample, policy)
    assert Decimal(d["equity_curve"][-1]["value"]) == Decimal("104.8")
    assert abs(Decimal(d["worst_drawdown"]) - Decimal("-18") / 112) < Decimal("1e-27")


@pytest.mark.parametrize(
    "change", ["weights", "currency", "duplicate", "zero", "order", "adjustment"]
)
def test_rejects_invalid_financial_semantics(sample, policy, change):
    h = sample["records"][0]["payload"]
    if change == "weights":
        sample["options"]["weights"]["PORTFOLIO"] = "0.9"
    elif change == "currency":
        h["currency"] = "INR"
    elif change == "duplicate":
        h["closes"].append(h["closes"][-1])
    elif change == "zero":
        h["closes"][0]["price"] = "0"
    elif change == "order":
        h["closes"].reverse()
    elif change == "adjustment":
        h["adjustment"] = "raw"
    with pytest.raises(ValueError):
        calculate(sample, policy)


def test_initial_cost_and_no_drawdown(sample, policy):
    for row in sample["records"][0]["payload"]["closes"]:
        row["price"] = "100"
    sample["options"]["initial_cost_bps"] = "100"
    d = calculate(sample, policy)
    assert Decimal(d["initial_cost"]) == 1 and Decimal(d["total_return"]) == Decimal("-0.01")
    assert Decimal(d["worst_drawdown"]) == Decimal("-0.01")


def test_random_paths_against_fraction_reference(sample, policy):
    import random
    from fractions import Fraction

    rng = random.Random(420)
    rows = sample["records"][0]["payload"]["closes"]
    for _ in range(40):
        values = [rng.randint(1, 500) for _ in rows]
        for row, v in zip(rows, values, strict=True):
            row["price"] = str(v)
        d = calculate(sample, policy)
        peak = Fraction(100)
        minimum = Fraction(0)
        for v in values:
            value = Fraction(100 * v, values[0])
            peak = max(peak, value)
            minimum = min(minimum, value / peak - 1)
        assert abs(float(d["worst_drawdown"]) - float(minimum)) < 1e-12
