"""Fixed-weight buy-and-hold stress paths; no rebalancing or dividend double counting."""

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .boundary import Currency, Day, Identifier, Model, Nonnegative, Positive, Probability

PROJECT_ID = "MDP-04"


class Close(Model):
    date: Day
    price: Positive


class History(Model):
    instrument: Identifier
    currency: Currency
    adjustment: Literal["split_dividend_adjusted"]
    closes: Annotated[list[Close], Field(min_length=2, max_length=10000)]


class Options(Model):
    weights: Annotated[dict[Identifier, Probability], Field(min_length=1, max_length=50)]
    capital: Positive
    currency: Currency
    initial_cost_bps: Annotated[Nonnegative, Field(lt=10000)]

    @model_validator(mode="after")
    def allocation(self):
        if sum(self.weights.values()) != Decimal(1):
            raise ValueError("Weights must sum exactly to one")
        return self


def payload_schema():
    return History.model_json_schema()


def analyze(records, raw_options, as_of):
    options = Options.model_validate(raw_options)
    histories, citations = {}, {}
    for record in records:
        history = History.model_validate(record.payload)
        if history.instrument in histories or history.currency != options.currency:
            raise ValueError("Duplicate instrument or currency mismatch")
        values = {}
        previous = None
        for close in history.closes:
            if (previous is not None and close.date <= previous) or close.date > min(
                as_of.date(), record.published_at.date()
            ):
                raise ValueError("Strict increasing eligible close dates required")
            values[close.date] = close.price
            previous = close.date
        histories[history.instrument] = values
        citations[history.instrument] = record.source_id
    if set(histories) != set(options.weights):
        raise ValueError("Every holding needs history; no silent proxy")
    dates = sorted(set.intersection(*(set(v) for v in histories.values())))
    if len(dates) < 2:
        raise ValueError("Insufficient common sessions")
    invested = options.capital * (1 - options.initial_cost_bps / 10000)
    quantities = {a: invested * w / histories[a][dates[0]] for a, w in options.weights.items()}
    curve = []
    peak = options.capital
    peak_date = dates[0]
    worst = Decimal(0)
    worst_peak = worst_trough = dates[0]
    recovery = None
    worst_peak_value = peak
    for date in dates:
        value = sum((quantities[a] * histories[a][date] for a in quantities), Decimal(0))
        if value > peak:
            peak, peak_date = value, date
        drawdown = value / peak - 1
        if drawdown < worst:
            worst, worst_peak, worst_trough = drawdown, peak_date, date
            worst_peak_value, recovery = peak, None
        elif worst < 0 and recovery is None and date > worst_trough and value >= worst_peak_value:
            recovery = date
        curve.append({"date": date, "value": value, "drawdown": drawdown})
    common = set(dates)
    dropped = {a: [d for d in values if d not in common] for a, values in histories.items()}
    return {
        "currency": options.currency,
        "capital": options.capital,
        "initial_cost": options.capital - invested,
        "quantities": quantities,
        "equity_curve": curve,
        "total_return": curve[-1]["value"] / options.capital - 1,
        "worst_drawdown": worst,
        "final_drawdown": curve[-1]["drawdown"],
        "peak_date": worst_peak,
        "trough_date": worst_trough,
        "recovery_date": recovery,
        "recovery_status": "not_applicable"
        if worst == 0
        else "observed"
        if recovery
        else "unobserved",
        "dropped_dates": dropped,
        "source_by_instrument": citations,
        "convention": "fixed initial allocation; adjusted prices; buy-and-hold; initial costs only",
    }, [
        "Historical/synthetic research, not a forecast; tax, ongoing costs and FX are not modeled.",
        *(
            ["Non-common sessions dropped explicitly; no forward fill."]
            if any(dropped.values())
            else []
        ),
    ]
