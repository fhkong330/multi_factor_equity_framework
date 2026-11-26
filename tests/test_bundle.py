"""Offline calendar policy and Data Bundle integration tests."""
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from src.calendar import ExchangeCalendar, MonthlyRebalance, monthly_rebalance_schedule
from src.config import CONFIG
from src.data.bundle import load_data_bundle
from src.data.market import MissingCoverageError, save_market_data
from src.data.storage import fingerprint, read_json, write_json
from src.paths import DATA_BUNDLE_REPORT, FF3_SOURCE, owned_output_path

JAN_30 = date(2024, 1, 30)
JAN_31 = date(2024, 1, 31)
FEB_1 = date(2024, 2, 1)
SESSIONS = (JAN_30, JAN_31, FEB_1)


@unittest.skipUnless(find_spec("exchange_calendars"), "exchange-calendars is not installed")
class NyseCalendarTests(unittest.TestCase):
    def test_holiday_and_hurricane_sandy_closures(self):
        calendar = ExchangeCalendar()
        self.assertEqual(calendar.sessions(date(2024, 7, 3), date(2024, 7, 5)),
                         (date(2024, 7, 3), date(2024, 7, 5)))
        self.assertEqual(calendar.sessions(date(2012, 10, 26), date(2012, 10, 31)),
                         (date(2012, 10, 26), date(2012, 10, 31)))

    def test_unsupported_dates_and_weekend_month_end(self):
        calendar = ExchangeCalendar()
        with self.assertRaisesRegex(ValueError, "outside supported dates"):
            calendar.sessions(date(1800, 1, 1), date(1800, 1, 31))
        end = date(2024, 8, 31)
        sessions = calendar.sessions(date(2024, 8, 29), end)
        self.assertEqual(monthly_rebalance_schedule(sessions, end, as_of=date(2024, 9, 1)),
                         (MonthlyRebalance(date(2024, 8, 30)),))


class MonthlyScheduleTests(unittest.TestCase):
    def test_last_session_and_incomplete_final_month(self):
        result = monthly_rebalance_schedule(SESSIONS, FEB_1, as_of=date(2024, 2, 2))
        self.assertEqual(result, (MonthlyRebalance(JAN_31),))
        self.assertIsNone(result[0].execution_date)
        self.assertEqual(monthly_rebalance_schedule(SESSIONS[:2], JAN_31, as_of=JAN_31), ())
        with self.assertRaises(ValueError):
            monthly_rebalance_schedule((JAN_31, JAN_31), JAN_31)


class BundleTests(unittest.TestCase):
    def setUp(self):
        work = owned_output_path("tests/.work")
        work.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=work)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for target, options in (
            ("src.paths.PROJECT_ROOT", {"new": self.root}),
            ("socket.socket.connect", {"side_effect": AssertionError("Network prohibited")}),
            ("src.data.polygon.get_polygon_api_key", {"side_effect": AssertionError("Secret lookup prohibited")}),
            ("src.data.bundle.ExchangeCalendar", {}),
        ):
            guard = patch(target, **options)
            mocked = guard.start()
            self.addCleanup(guard.stop)
        mocked.return_value.sessions.return_value = SESSIONS
        mocked.return_value.identity = {"library": "fixture", "version": "1", "calendar": "XNYS"}
        self.config = replace(CONFIG, eligibility_min_observations=1)
        records = [{"ticker": "AAPL", "wikipedia_symbol": "AAPL",
                    "company_name": "Apple", "gics_sector": "Technology"}]
        snapshot = {"schema_version": 1, "source": CONFIG.universe_source,
                    "retrieved_at": "2026-11-12T00:00:00+00:00",
                    "records": records, "records_sha256": fingerprint(records)}
        name = f"sp500_{fingerprint(snapshot)}.json"
        write_json(f"datasets/reference/{name}", snapshot)
        write_json("datasets/reference/sp500_latest.json", {"snapshot": name})
        (self.root / FF3_SOURCE).write_text(",Mkt-RF,SMB,HML,RF\n202401,1,2,3,0.5\n", encoding="utf-8")

    def seed(self, ticker):
        rows = [{"date": day, "ticker": ticker, "open": close, "high": close, "low": close,
                 "close": close, "adj_close": None, "volume": 100.0}
                for day, close in zip(SESSIONS, (100.0, 101.0, 103.0))]
        save_market_data(ticker, rows, [{"start": JAN_30.isoformat(), "end": FEB_1.isoformat(),
                                       "retrieved_at": "2026-11-12T00:00:00+00:00",
                                       "status": "checked_data", "row_count": 3}])

    def load(self):
        return load_data_bundle(self.config, start=JAN_30, end=FEB_1)

    def test_bundle_integration_and_cache_reuse(self):
        self.seed("AAPL")
        self.seed("SPY")
        bundle = self.load()
        self.assertEqual(bundle.sessions, SESSIONS)
        self.assertEqual(bundle.rebalances, (MonthlyRebalance(JAN_31),))
        self.assertEqual({row["ticker"] for row in bundle.benchmark.rows}, {"SPY"})
        self.assertEqual(len(bundle.processed.market), 6)
        self.assertTrue(all(row["adj_close"] is None for row in bundle.raw_market.rows))
        self.assertTrue(all(row["adj_close"] == row["close"] for row in bundle.processed.market))
        self.assertAlmostEqual(bundle.processed.daily_returns[3]["return_value"], 0.01)
        self.assertTrue(bundle.processed.eligibility[-1]["eligible"])
        self.assertEqual(bundle.ff3[0]["rf"], 0.005)
        self.assertIsNone(bundle.ff3[0]["available_on"])
        self.assertEqual(read_json(DATA_BUNDLE_REPORT), bundle.provenance)
        self.assertEqual(set(bundle.provenance["market_source_sha256"]), {"AAPL", "SPY"})
        with (patch("src.data.processed.calculate_daily_returns", side_effect=AssertionError("Expected cache hit")),
              patch("src.data.reference.parse_ff3_monthly", side_effect=AssertionError("Expected cache hit"))):
            self.assertEqual(self.load().processed, bundle.processed)

    def test_missing_market_and_benchmark_coverage(self):
        with self.assertRaises(MissingCoverageError) as failure:
            self.load()
        self.assertEqual(set(failure.exception.gaps), {"AAPL"})
        self.seed("AAPL")
        with self.assertRaises(MissingCoverageError) as failure:
            self.load()
        self.assertEqual(set(failure.exception.gaps), {"SPY"})
        self.assertFalse((self.root / DATA_BUNDLE_REPORT).exists())

    def test_missing_ff3_and_guarded_report(self):
        self.seed("AAPL")
        self.seed("SPY")
        with patch("src.data.bundle.DATA_BUNDLE_REPORT", Path("../outside.json")):
            with self.assertRaises(ValueError):
                self.load()
        (self.root / FF3_SOURCE).write_text(",Mkt-RF,SMB,HML,RF\n202402,1,2,3,0.5\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing observation months.*2024-01"):
            self.load()

    def test_network_config_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "allow_network=False"):
            load_data_bundle(replace(self.config, allow_network=True))

    def test_manual_sample_bypasses_production_snapshot(self):
        from src.data.universe import load_universe

        sample = {**load_universe(), "source": "manual_verification_sample",
                  "current_constituents": False}
        self.seed("AAPL")
        self.seed("SPY")
        with patch("src.data.bundle.load_universe", side_effect=AssertionError("Production lookup")):
            result = load_data_bundle(self.config, start=JAN_30, end=FEB_1, sample_universe=sample)
        self.assertEqual(result.universe, sample)
        self.assertTrue((self.root / DATA_BUNDLE_REPORT.with_name("sample_data_bundle.json")).exists())
        self.assertFalse((self.root / DATA_BUNDLE_REPORT).exists())
