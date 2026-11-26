"""One raw-factor interface for all registered calculation implementations."""
from collections.abc import Sequence
from math import isfinite
from types import MappingProxyType

from ...contracts import FactorRow
from ..inputs import FactorInputs, FactorWindow
from .metadata import CalculationAxis, FactorSpec, FactorVariant
from .registry import REGISTRY, FactorRegistry


class RegisteredFactorCalculator:
    def __init__(self, registry: FactorRegistry = REGISTRY):
        self.registry = registry

    def calculate_panel(self, panel, spec: FactorSpec, *, include_legacy: bool = False):
        if self.registry.get(spec.factor_id) != spec:
            raise ValueError("Requested metadata differs from the registry.")
        if spec.variant == FactorVariant.LEGACY and not include_legacy:
            raise ValueError("Legacy factor calculation requires explicit opt-in.")
        missing = set(spec.required_inputs) - panel.inputs.input_fields
        if missing:
            raise ValueError(f"Missing required input fields: {sorted(missing)}")
        implementation = self.registry.panel_calculation(spec.factor_id)
        if implementation is None:
            raise ValueError(f"No executable panel implementation for {spec.factor_id}.")
        return panel.finalize(implementation(panel), spec)

    def calculate(self, inputs: FactorInputs, specs: Sequence[FactorSpec] | None = None, *,
                  include_legacy: bool = False) -> list[FactorRow]:
        selected = tuple(specs) if specs is not None else self.registry.select(include_legacy=include_legacy)
        if len({spec.factor_id for spec in selected}) != len(selected):
            raise ValueError("Duplicate factor IDs in calculation request.")
        result = []
        panel = None
        for spec in selected:
            if self.registry.get(spec.factor_id) != spec:
                raise ValueError("Requested metadata differs from registered metadata.")
            if spec.variant == FactorVariant.LEGACY and not include_legacy:
                raise ValueError("Legacy factor calculation requires explicit opt-in.")
            if spec.lookback_sessions is None:
                raise ValueError("Calculation requires an established lookback.")
            missing = set(spec.required_inputs) - inputs.input_fields
            if missing:
                raise ValueError(f"Missing required input fields for {spec.factor_id}: {sorted(missing)}")
            if self.registry.panel_calculation(spec.factor_id) is not None:
                if panel is None:
                    from .panel import MarketPanel
                    panel = MarketPanel(inputs)
                values = self.calculate_panel(panel, spec, include_legacy=include_legacy)
                for day in inputs.sessions:
                    for ticker in inputs.tickers:
                        value = values.at[day, ticker]
                        finite = isfinite(value)
                        result.append({
                            "date": day, "ticker": ticker, "factor_id": spec.factor_id,
                            "value": float(value) if finite else None,
                            "observed_through": day if finite else None,
                            "available_on": day if finite else None,
                        })
                continue
            calculation = self.registry.calculation(spec.factor_id)
            for index, day in enumerate(inputs.sessions):
                sessions = inputs.sessions[max(0, index + 1 - spec.lookback_sessions):index + 1]
                observations = MappingProxyType({
                    (session, ticker): observation
                    for session in sessions for ticker in inputs.tickers
                    if (observation := inputs.observations.get((session, ticker))) is not None
                })
                window = FactorWindow(sessions, inputs.tickers, observations, (), spec.required_inputs)
                ready = tuple(ticker for ticker in inputs.tickers
                              if len(sessions) == spec.lookback_sessions
                              and all(all(value is not None for value in window.series(ticker, field))
                                      for field in spec.required_inputs))
                if spec.calculation_axis == CalculationAxis.CROSS_SECTIONAL:
                    ready = tuple(t for t in ready if window.observation(day, t).eligible is True)
                window = FactorWindow(sessions, inputs.tickers, observations, ready, spec.required_inputs)
                values = dict(calculation(window)) if ready else {}
                if not set(values).issubset(ready):
                    raise ValueError("Factor returned unknown or unavailable tickers.")
                for ticker in inputs.tickers:
                    value = values.get(ticker)
                    if value is not None and (type(value) not in (int, float) or not isfinite(value)):
                        raise ValueError("Factor output must be finite numeric data or null.")
                    result.append({
                        "date": day, "ticker": ticker, "factor_id": spec.factor_id,
                        "value": float(value) if value is not None else None,
                        "observed_through": day if value is not None else None,
                        "available_on": day if value is not None else None,
                    })
        return sorted(result, key=lambda row: (row["date"], row["ticker"], row["factor_id"]))
