"""Compare a stress portfolio and benchmark on one declared session calendar."""

import argparse
import sys
from datetime import UTC, datetime
from decimal import Context, Decimal, localcontext
from typing import Annotated

from pydantic import Field

from .boundary import (
    Day,
    Identifier,
    Model,
    Nonnegative,
    Policy,
    Request,
    admitted,
    canonical,
    digest,
    read_json,
    serial,
)
from .engine import History, Options, analyze


class ComparisonPlan(Model):
    calendar_id: Identifier
    sessions: Annotated[list[Day], Field(min_length=2, max_length=10000)]
    benchmark: Identifier
    benchmark_initial_cost_bps: Annotated[Nonnegative, Field(lt=10000)]


def compare(raw, policy_raw, principal, *, now=None):
    request = Request.model_validate(raw)
    policy = Policy.model_validate(policy_raw)
    clock = now or datetime.now(UTC)
    if clock.tzinfo is None or clock.utcoffset().total_seconds() or request.as_of > clock:
        raise ValueError("UTC cutoff must be available")
    records = admitted(request, policy, principal, clock)
    options = dict(request.options)
    if "comparison" not in options:
        raise ValueError("Explicit comparison calendar and benchmark required")
    plan = ComparisonPlan.model_validate(options.pop("comparison"))
    sessions = plan.sessions
    if sessions != sorted(set(sessions)) or sessions[-1] > request.as_of.date():
        raise ValueError("Calendar sessions must be unique, increasing and available")
    with localcontext(Context(prec=60)):
        portfolio_options = Options.model_validate(options)
        if plan.benchmark in portfolio_options.weights:
            raise ValueError("Use a separately declared benchmark")
        by_instrument = {}
        for record in records:
            history = History.model_validate(record.payload)
            if history.instrument in by_instrument:
                raise ValueError("Use exactly one history per instrument")
            dates = [row.date for row in history.closes]
            if dates != sorted(set(dates)) or dates[-1] > min(
                request.as_of.date(), record.published_at.date()
            ):
                raise ValueError("Inconsistent eligible history dates")
            selected = [row for row in history.closes if sessions[0] <= row.date <= sessions[-1]]
            if [row.date for row in selected] != sessions:
                raise ValueError("History does not match the declared session calendar")
            payload = {**record.payload, "closes": [serial(row) for row in selected]}
            by_instrument[history.instrument] = record.model_copy(update={"payload": payload})
        if set(by_instrument) != set(portfolio_options.weights) | {plan.benchmark}:
            raise ValueError("Missing or unexpected portfolio or benchmark history")
        benchmark_record = by_instrument.pop(plan.benchmark)
        benchmark_options = {
            **options,
            "weights": {plan.benchmark: "1"},
            "initial_cost_bps": serial(plan.benchmark_initial_cost_bps),
        }
        portfolio, _ = analyze(list(by_instrument.values()), options, request.as_of)
        benchmark, _ = analyze([benchmark_record], benchmark_options, request.as_of)
        relative = []
        for left, right in zip(portfolio["equity_curve"], benchmark["equity_curve"], strict=True):
            relative.append(
                {
                    "date": left["date"],
                    "portfolio_to_benchmark_return": left["value"] / right["value"] - Decimal(1),
                }
            )
        data = {
            "calendar_id": plan.calendar_id,
            "calendar_sha256": digest(sessions),
            "as_of": request.as_of,
            "benchmark_id": plan.benchmark,
            "portfolio": portfolio,
            "benchmark": benchmark,
            "relative_path": relative,
            "total_return_difference": portfolio["total_return"] - benchmark["total_return"],
            "source_payload_sha256": {r.source_id: r.payload_sha256 for r in records},
            "warnings": [
                "Calendar and adjusted-price assertions require operator review. No proxy or gap fill is applied.",
                "Reported returns are historical research under declared entry costs.",
            ],
        }
        result = serial(
            {"schema_version": "stress-benchmark-v1", "data": data, "output_sha256": digest(data)}
        )
    if len(canonical(result).encode()) > 8_000_000:
        raise ValueError("Result exceeds output limit")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--principal", required=True)
    args = parser.parse_args()
    try:
        print(canonical(compare(read_json(args.file), read_json(args.policy), args.principal)))
        return 0
    except (ValueError, OSError, ArithmeticError, RecursionError):
        print(
            "Benchmark comparison rejected. Check the inputs, rights and declared sessions.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
