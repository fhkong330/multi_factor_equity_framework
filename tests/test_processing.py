"""Synthetic tests for Task 4C processing and guarded persistence."""
import math
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import patch

from src.config import CONFIG
from src.data.market import save_market_data
from src.data.processed import process_cached_market_data, process_market_data
from src.data.processing import (SPLIT_ADJUSTED, MarketQualityError, build_historical_eligibility,
                                 clean_market_data, previous_sessions, validate_market_data)
from src.paths import MARKET_QUALITY_REPORT, PROCESSED_MARKET, owned_output_path

FRIDAY = date(2024, 1, 12)
TUESDAY = date(2024, 1, 16)
WEDNESDAY = date(2024, 1, 17)
THURSDAY = date(2024, 1, 18)
SESSIONS = [FRIDAY, TUESDAY, WEDNESDAY, THURSDAY]
MANIFEST = {"ticker": "SPY", "provider": "polygon_massive", "adjusted": True}
POLICY = replace(CONFIG, eligibility_min_observations=2, eligibility_min_price=5,
                 eligibility_min_volume=10)


def bar(day, close=100.0, **changes):
    return {"date": day, "ticker": "SPY", "open": close, "high": close + 1,
            "low": close - 1, "close": close, "adj_close": None, "volume": 100.0, **changes}


class MarketProcessingTests(unittest.TestCase):
    def setUp(self):
        parent = owned_output_path("tests/.work")
        parent.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for target, options in (
            ("src.paths.PROJECT_ROOT", {"new": self.root}),
            ("socket.socket.connect", {"side_effect": AssertionError("Network prohibited")}),
            ("src.data.polygon.get_polygon_api_key", {"side_effect": AssertionError("Secret lookup prohibited")}),
        ):
            guard = patch(target, **options)
            guard.start()
            self.addCleanup(guard.stop)

    def process(self, rows, sessions=SESSIONS, *, config=POLICY, manifest=MANIFEST):
        return process_market_data(rows, sessions, source_manifests={"SPY": manifest}, config=config)

    def test_clean_order_and_ohlcv_diagnostics(self):
        raw = [bar(TUESDAY, high=98, volume=-1), bar(FRIDAY.isoformat(), ticker=" spy "),
               bar(WEDNESDAY, open=None, low=float("nan"), volume=0),
               bar(THURSDAY, close=0)]
        clean = clean_market_data(raw)
        self.assertEqual(clean[1]["date"], FRIDAY)
        self.assertEqual(clean[1]["ticker"], "SPY")
        issues = validate_market_data(clean, previous_sessions(SESSIONS))
        self.assertEqual({issue["code"] for issue in issues},
                         {"ohlc_bounds", "invalid_sign", "out_of_order", "missing_value",
                          "nonfinite_value", "zero_volume"})
        result = self.process(raw)
        self.assertEqual(len(result.market), 4)
        self.assertTrue(math.isnan(result.market[2]["low"]))
        self.assertEqual(result.quality["invalid_observations"], 3)
        self.assertTrue(all(row["return_value"] is None for row in result.daily_returns))

    def test_duplicate_normalized_keys_and_invalid_types_block_publication(self):
        for rows, code in (
            ([bar(FRIDAY), bar(FRIDAY.isoformat(), ticker="spy")], "duplicate_key"),
            ([bar(FRIDAY, volume="100")], "nonnumeric_value"),
            ([bar("2024-01-12T00:00:00")], "invalid_key"),
        ):
            with self.subTest(code=code), self.assertRaises(MarketQualityError) as failure:
                self.process(rows)
            self.assertIn(code, {issue["code"] for issue in failure.exception.issues})
        self.assertFalse((self.root / PROCESSED_MARKET).exists())

    def test_basis_provenance_and_immutable_input(self):
        raw = [bar(FRIDAY), bar(TUESDAY, 101)]
        self.assertEqual(self.process(raw).market[0]["adj_close"], 100)
        self.assertIsNone(raw[0]["adj_close"])
        for manifest in ({**MANIFEST, "adjusted": False}, {}, {**MANIFEST, "adjusted": 1}):
            result = self.process(raw, manifest=manifest)
            self.assertIsNone(result.market[0]["adj_close"])
            self.assertIsNone(result.daily_returns[1]["return_value"])
            self.assertIn("unapproved_price_basis", result.eligibility[1]["reasons"])

    def test_realized_returns_holidays_gaps_and_large_move(self):
        result = self.process([bar(FRIDAY), bar(TUESDAY, 160), bar(THURSDAY, 170)])
        first, next_bar, gap = result.daily_returns
        self.assertIsNone(first["return_value"])
        self.assertEqual(next_bar["date"], TUESDAY)
        self.assertEqual(next_bar["previous_session"], FRIDAY)
        self.assertAlmostEqual(next_bar["return_value"], 0.6)
        self.assertEqual(gap["previous_session"], WEDNESDAY)
        self.assertIsNone(gap["return_value"])
        self.assertEqual(result.quality["issue_counts"], {"missing_previous_session": 1, "large_daily_move": 1})
        self.assertTrue(result.eligibility[1]["eligible"])

    def test_invalid_prior_session_and_non_session_bar(self):
        result = self.process([bar(FRIDAY, low=0), bar(TUESDAY),
                               bar(date(2024, 1, 15)), bar(WEDNESDAY, 101)])
        self.assertEqual(result.quality["issue_counts"]["non_session_date"], 1)
        self.assertIsNone(result.daily_returns[2]["return_value"])
        self.assertAlmostEqual(result.daily_returns[3]["return_value"], 0.01)

    def test_ticker_with_only_non_session_bars(self):
        off_sessions = [date(2024, 1, 13), date(2024, 1, 15)]
        result = self.process([bar(day) for day in off_sessions])
        self.assertEqual(result.quality["issue_counts"], {"non_session_date": 2})
        self.assertEqual([issue["date"] for issue in result.quality["issues"]],
                         [day.isoformat() for day in off_sessions])
        self.assertTrue(all(row["return_value"] is None for row in result.daily_returns))
        self.assertTrue(all(not row["eligible"] and row["valid_observations"] == 0
                            for row in result.eligibility))

    def test_mixed_session_coverage_reports_only_observed_history_gaps(self):
        rows = [bar(FRIDAY), bar(date(2024, 1, 15)), bar(date(2024, 1, 15), ticker="AAPL"),
                bar(WEDNESDAY), bar(THURSDAY, 101)]
        result = self.process(rows)
        self.assertEqual(result.quality["issue_counts"],
                         {"out_of_order": 1, "non_session_date": 2, "missing_previous_session": 1})
        self.assertIsNone(result.daily_returns[-2]["return_value"])
        self.assertAlmostEqual(result.daily_returns[-1]["return_value"], 0.01)
        self.assertEqual([row["valid_observations"] for row in result.eligibility], [1, 0, 1, 2, 3])

    def test_direct_eligibility_excludes_non_sessions_with_empty_invalid_keys(self):
        rows = [bar(day, adj_close=100) for day in
                (FRIDAY, date(2024, 1, 15), TUESDAY, WEDNESDAY, date(2024, 1, 20))]
        result = build_historical_eligibility(
            rows, {"SPY": SPLIT_ADJUSTED}, set(), POLICY, sessions=previous_sessions(SESSIONS)
        )
        self.assertEqual([row["valid_observations"] for row in result], [1, 1, 2, 3, 3])
        self.assertEqual([row["eligible"] for row in result], [False, False, True, True, False])
        self.assertIn("invalid_observation", result[1]["reasons"])
        self.assertIn("invalid_observation", result[-1]["reasons"])

    def test_eligibility_thresholds_are_causal_and_independent_of_returns(self):
        prefix = [bar(FRIDAY, 4), bar(TUESDAY, volume=2)]
        before = self.process(prefix)
        after = self.process(prefix + [bar(THURSDAY, 110)])
        self.assertEqual(before.eligibility, after.eligibility[:2])
        self.assertEqual(before.daily_returns, after.daily_returns[:2])
        self.assertEqual(before.eligibility[0]["reasons"], ["below_min_price", "insufficient_history"])
        self.assertEqual(before.eligibility[1]["reasons"], ["below_min_volume"])
        self.assertTrue(after.eligibility[-1]["eligible"])
        self.assertIsNone(after.daily_returns[-1]["return_value"])

    def test_cache_reuse_and_invalidation(self):
        rows = [bar(FRIDAY), bar(TUESDAY)]
        first = self.process(rows)
        with patch("src.data.processed.validate_market_data", side_effect=AssertionError("Expected cache hit")):
            self.assertEqual(self.process(rows), first)
        changed = self.process(rows, config=replace(POLICY, eligibility_min_observations=3))
        self.assertFalse(changed.eligibility[-1]["eligible"])
        changed = self.process([bar(FRIDAY), bar(TUESDAY, 101)])
        self.assertNotEqual(first.manifest["input_sha256"], changed.manifest["input_sha256"])
        changed_sessions = self.process(rows, sessions=SESSIONS[:2])
        self.assertNotEqual(changed.manifest["sessions_sha256"], changed_sessions.manifest["sessions_sha256"])
        (self.root / PROCESSED_MARKET / "daily_returns.parquet").write_bytes(b"corrupt")
        self.assertEqual(self.process(rows, sessions=SESSIONS[:2]).daily_returns, changed_sessions.daily_returns)

    def test_cached_spy_input_is_immutable_and_requires_checked_sessions(self):
        checks = [{"start": FRIDAY.isoformat(), "end": TUESDAY.isoformat(),
                   "retrieved_at": "2026-11-11T00:00:00+00:00",
                   "row_count": 2, "status": "checked_data"}]
        save_market_data("SPY", [bar(FRIDAY), bar(TUESDAY, 101)], checks)
        raw_dir = self.root / "datasets/raw"
        before = {path: path.read_bytes() for path in raw_dir.rglob("*") if path.is_file()}
        result = process_cached_market_data(["SPY"], SESSIONS[:2], POLICY)
        self.assertAlmostEqual(result.daily_returns[-1]["return_value"], 0.01)
        self.assertEqual({path: path.read_bytes() for path in before}, before)
        with self.assertRaisesRegex(ValueError, "Unchecked acquisition coverage"):
            process_cached_market_data(["SPY"], SESSIONS, POLICY)

    def test_guarded_paths_and_invalid_sessions(self):
        with patch("src.data.processed.PROCESSED_MARKET", Path("../outside")):
            with self.assertRaises(ValueError):
                self.process([bar(FRIDAY)])
        with patch("src.data.processed.MARKET_QUALITY_REPORT", Path("../outside.json")):
            with self.assertRaises(ValueError):
                self.process([bar(FRIDAY)])
        self.assertFalse((self.root / MARKET_QUALITY_REPORT).exists())
        for sessions in ([], [TUESDAY, FRIDAY], [FRIDAY, FRIDAY]):
            with self.assertRaises(ValueError):
                self.process([bar(FRIDAY)], sessions=sessions)
