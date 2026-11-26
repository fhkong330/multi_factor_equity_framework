"""Synthetic demonstration factors for interface verification."""
from bisect import bisect_left, bisect_right

from .metadata import CalculationAxis, FactorCategory, FactorSource, FactorSpec, FactorVariant
from .registry import FactorRegistry


def close_delta(window):
    values = {}
    for ticker in window.ready_tickers:
        previous, current = window.series(ticker, "close")
        values[ticker] = current - previous
    return values


def close_percentile(window):
    values = window.cross_section("close")
    ordered = sorted(values.values())
    return {
        ticker: (bisect_left(ordered, value) + 1 + bisect_right(ordered, value)) / (2 * len(ordered))
        for ticker, value in values.items()
    }


def register_demonstrations(registry: FactorRegistry) -> None:
    """Register explicit demo provenance, independently of original projects."""
    common = dict(
        source=FactorSource.DEMONSTRATION, version="1", variant=FactorVariant.CAUSAL,
        required_inputs=("close",), tags=("synthetic", "interface_verification"),
    )
    registry.register(FactorSpec(
        factor_id="demonstration.close_delta.causal.v1", name="Synthetic close difference",
        source_reference="src/alpha/library/demonstration.py::close_delta",
        category=FactorCategory.MOMENTUM, lookback_sessions=2,
        calculation_axis=CalculationAxis.TIME_SERIES,
        description="Current close minus the exact preceding exchange-session close.",
        **common,
    ), close_delta)
    registry.register(FactorSpec(
        factor_id="demonstration.close_percentile.causal.v1", name="Synthetic cross-sectional percentile",
        source_reference="src/alpha/library/demonstration.py::close_percentile",
        category=FactorCategory.RANGE_LOCATION, lookback_sessions=1,
        calculation_axis=CalculationAxis.CROSS_SECTIONAL,
        description="Average-tie percentile of current closes among eligible, valid and available peers.",
        **common,
    ), close_percentile)
