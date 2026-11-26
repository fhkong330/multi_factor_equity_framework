"""Offline registry, metadata, session-axis and causality regression tests."""
import unittest
from dataclasses import replace
from datetime import date
from unittest.mock import patch

from src.alpha.inputs import FactorInputs
from src.alpha.library.calculator import RegisteredFactorCalculator
from src.alpha.library.demonstration import register_demonstrations
from src.alpha.library.metadata import CalculationAxis, FactorCategory, FactorSource, FactorVariant
from src.alpha.library.registry import FactorRegistry
from src.alpha.verify_library import synthetic_inputs


class FactorLibraryTests(unittest.TestCase):
    def setUp(self):
        for target in ("socket.socket.connect", "src.data.http.open_request",
                       "src.data.polygon.get_polygon_api_key"):
            guard = patch(target, side_effect=AssertionError("Network and secrets prohibited"))
            guard.start()
            self.addCleanup(guard.stop)
        self.registry = FactorRegistry()
        register_demonstrations(self.registry)
        self.calculator = RegisteredFactorCalculator(self.registry)
        self.inputs = synthetic_inputs()
        self.delta = self.registry.get("demonstration.close_delta.causal.v1")

    def values(self, rows, factor=None):
        factor = factor or self.delta.factor_id
        return {(row["date"], row["ticker"]): row for row in rows if row["factor_id"] == factor}

    def rebuild(self, *, rows=None, invalid=None, eligibility=None, availability=None):
        if rows is None:
            rows = [dict(item.market) for item in self.inputs.observations.values()]
        if eligibility is None:
            eligibility = [dict(date=row["date"], ticker=row["ticker"], eligible=True) for row in rows]
        return FactorInputs.from_market(
            rows, self.inputs.sessions, tickers=self.inputs.tickers,
            invalid_keys=invalid or set(), eligibility=eligibility, availability=availability,
        )

    def test_registration_discovery_and_filters(self):
        self.assertEqual(len(self.registry.select()), 2)
        self.assertEqual(self.registry.select(factor_ids=(self.delta.factor_id,)), (self.delta,))
        self.assertEqual(self.registry.select(category=FactorCategory.MOMENTUM,
                                             source=FactorSource.DEMONSTRATION,
                                             tags=("synthetic",), version="1"), (self.delta,))
        self.assertEqual(self.registry.select(tags=("not_present",)), ())
        self.assertEqual(self.registry.select(version="999"), ())
        with self.assertRaises(KeyError):
            self.registry.select(factor_ids=("unknown",))

    def test_duplicate_ids_and_metadata_validation(self):
        with self.assertRaises(ValueError):
            self.registry.register(self.delta)
        changes = [
            dict(factor_id="INVALID ID"), dict(source=""), dict(source_reference=" "),
            dict(required_inputs=("not_canonical",)), dict(required_inputs=("close", "close")),
            dict(lookback_sessions=0), dict(lookback_sessions=True), dict(lookback_sessions=None),
            dict(lag_policy="shift_in_formula"), dict(tags=("repeated", "repeated")),
            dict(calculation_axis="unspecified"), dict(description=""), dict(category="momentum"),
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.delta, **change)
        spec = replace(self.delta, factor_id="future.test.causal.v1", source="future")
        with self.assertRaises(TypeError):
            self.registry.register(spec, 123)
        with self.assertRaises(KeyError):
            self.registry.get(spec.factor_id)

    def test_legacy_excluded_in_discovery_and_explicit_calculation(self):
        legacy = replace(self.delta, factor_id="demonstration.delta.legacy.v1", variant=FactorVariant.LEGACY)
        self.registry.register(legacy, self.registry.calculation(self.delta.factor_id))
        self.assertEqual(len(self.registry.select()), 2)
        self.assertEqual(self.registry.select(variant=FactorVariant.LEGACY), (legacy,))
        self.assertEqual(self.registry.select(factor_ids=(legacy.factor_id,)), ())
        with self.assertRaises(ValueError):
            self.calculator.calculate(self.inputs, (legacy,))
        rows = self.calculator.calculate(self.inputs, (legacy,), include_legacy=True)
        self.assertEqual(len(rows), 6)

    def test_required_input_fields(self):
        rows = [dict(item.market) for item in self.inputs.observations.values()]
        del rows[0]["close"]
        with self.assertRaisesRegex(ValueError, "Missing required input"):
            self.calculator.calculate(self.rebuild(rows=rows))
        rows[0]["close"] = None
        result = self.values(self.calculator.calculate(self.rebuild(rows=rows)))
        self.assertIsNone(result[self.inputs.sessions[1], "AAA"]["value"])

    def test_session_missing_invalid_and_delayed_availability(self):
        second, third = self.inputs.sessions[1:]
        rows = self.calculator.calculate(self.inputs)
        values = self.values(rows)
        self.assertEqual(values[second, "AAA"]["value"], 2.0)
        self.assertIsNone(values[third, "BBB"]["value"])
        self.assertIsNone(values[self.inputs.sessions[0], "AAA"]["value"])
        invalid = self.rebuild(invalid={(second, "AAA")})
        values = self.values(self.calculator.calculate(invalid))
        self.assertIsNone(values[second, "AAA"]["value"])
        self.assertIsNone(values[third, "AAA"]["value"])
        availability = {key: key[0] for key in self.inputs.observations}
        availability[second, "AAA"] = third
        delayed = self.rebuild(availability=availability)
        values = self.values(self.calculator.calculate(delayed))
        self.assertIsNone(values[second, "AAA"]["value"])
        self.assertEqual(values[third, "AAA"]["value"], 2.0)

    def test_current_raw_factor_has_no_feature_lag(self):
        values = self.values(self.calculator.calculate(self.inputs))
        second = self.inputs.sessions[1]
        self.assertEqual(values[second, "AAA"],
                         dict(date=second, ticker="AAA", factor_id=self.delta.factor_id,
                              value=2.0, observed_through=second, available_on=second))

    def test_cross_section_uses_eligible_same_date_peers(self):
        rows = [dict(item.market) for item in self.inputs.observations.values()]
        eligibility = [dict(date=row["date"], ticker=row["ticker"],
                            eligible=row["ticker"] != "BBB") for row in rows]
        result = self.calculator.calculate(self.rebuild(eligibility=eligibility))
        ranks = self.values(result, "demonstration.close_percentile.causal.v1")
        first = self.inputs.sessions[0]
        self.assertEqual(ranks[first, "AAA"]["value"], 1.0)
        self.assertIsNone(ranks[first, "BBB"]["value"])
        # Time-series readiness uses valid data independently of eligibility.
        self.assertEqual(self.values(result)[self.inputs.sessions[1], "AAA"]["value"], 2.0)

    def test_future_extension_preserves_historical_values(self):
        before = self.calculator.calculate(self.inputs)
        after = self.calculator.calculate(synthetic_inputs(extended=True))
        self.assertEqual(before, [row for row in after if row["date"] <= self.inputs.sessions[-1]])

    def test_new_origin_new_factor_without_downstream_changes(self):
        spec = replace(self.delta, factor_id="custom.close.causal.v2", source="custom", version="2",
                       lookback_sessions=1, calculation_axis=CalculationAxis.TIME_SERIES,
                       description="Synthetic current close for extensibility test.")

        def current(window):
            self.assertTrue(all(day <= window.as_of for day, _ in window.observations))
            with self.assertRaises(ValueError):
                window.observation(date(2099, 1, 1), "AAA")
            return {ticker: window.series(ticker, "close")[-1] for ticker in window.ready_tickers}

        self.registry.register(spec, current)
        self.assertEqual(self.registry.select(source="custom", version="2"), (spec,))
        result = self.calculator.calculate(self.inputs, (spec,))
        self.assertEqual(result[0]["value"], 100.0)

    def test_bad_outputs_and_input_contracts_fail(self):
        spec = replace(self.delta, factor_id="custom.bad.causal.v1", source="custom")
        self.registry.register(spec, lambda _: {"AAA": float("nan")})
        with self.assertRaises(ValueError):
            self.calculator.calculate(self.inputs, (spec,))
        with self.assertRaises(ValueError):
            self.calculator.calculate(self.inputs, (self.delta, self.delta))
        no_code = replace(spec, factor_id="custom.no_code.causal.v1")
        self.registry.register(no_code)
        with self.assertRaisesRegex(ValueError, "No calculation"):
            self.calculator.calculate(self.inputs, (no_code,))
        with self.assertRaisesRegex(ValueError, "Missing historical eligibility"):
            self.rebuild(eligibility=[])

    def test_bundle_adapter_retains_missing_tickers_and_quality_masks(self):
        from types import SimpleNamespace
        rows = [dict(item.market) for item in self.inputs.observations.values()]
        day = self.inputs.sessions[0]
        bundle = SimpleNamespace(
            universe={"records": [{"ticker": "AAA"}, {"ticker": "BBB"}, {"ticker": "EMPTY"}]},
            sessions=self.inputs.sessions,
            processed=SimpleNamespace(
                market=rows + [{**rows[0], "ticker": "SPY"}],
                eligibility=[dict(date=row["date"], ticker=row["ticker"], eligible=True) for row in rows]
                            + [dict(date=day, ticker="SPY", eligible=True)],
                quality={"issues": [dict(date=day.isoformat(), ticker="AAA", handling="retain_exclude")]},
            ),
        )
        inputs = FactorInputs.from_bundle(bundle)
        self.assertEqual(inputs.tickers, ("AAA", "BBB", "EMPTY"))
        self.assertTrue(inputs.observations[day, "AAA"].invalid)
        result = self.calculator.calculate(inputs)
        self.assertTrue(all(row["value"] is None for row in result if row["ticker"] == "EMPTY"))


if __name__ == "__main__":
    unittest.main()
