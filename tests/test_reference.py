"""Offline reference-data tests with isolated synthetic fixtures."""
import hashlib
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from src.config import CONFIG
from src.data.market import MarketDataResult, MissingCoverageError
from src.data.reference import load_ff3_monthly, load_spy_benchmark, parse_ff3_monthly
from src.data.storage import read_json
from src.paths import FF3_PARQUET, FF3_REPORT, FF3_SOURCE, owned_output_path

HEADER = ",Mkt-RF,SMB,HML,RF\n"
MONTHLY = "202401,2.00,-1.00,0.50,0.40\n202402,-3.00,1.00,0.20,0.42\n"


class FF3ParserTests(unittest.TestCase):
    def test_monthly_conversion_and_annual_exclusion(self):
        text = ("\ufeffThis file contains monthly and annual data.\n\n" + HEADER + MONTHLY
                + "\n Annual Factors: January-December \n" + HEADER
                + "2024,99,99,99,99\nCopyright notice\n")
        rows = parse_ff3_monthly(text)
        self.assertEqual(rows, [
            {"date": date(2024, 1, 31), "available_on": None,
             "mkt_rf": 0.02, "smb": -0.01, "hml": 0.005, "rf": 0.004},
            {"date": date(2024, 2, 29), "available_on": None,
             "mkt_rf": -0.03, "smb": 0.01, "hml": 0.002, "rf": 0.0042},
        ])
        self.assertEqual(parse_ff3_monthly(HEADER + MONTHLY + "2024,9,9,9,9\n"), rows)

    def test_invalid_months_and_values(self):
        for extra, error in [
            ("202402,1,1,1,1", "Duplicate"),
            ("202404,1,1,1,1", "Missing FF3 month"),
            ("202312,1,1,1,1", "chronological"),
            ("202413,1,1,1,1", "Invalid FF3 month"),
            ("202403,1,,1,1", "numeric value"),
            ("202403,1,not-a-number,1,1", "numeric value"),
            ("202403,1,NaN,1,1", "nonfinite"),
            ("202403,1,-99.99,1,1", "Missing"),
            ("202403,1,1,1", "Invalid FF3 monthly row"),
        ]:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, error):
                parse_ff3_monthly(HEADER + MONTHLY + extra)


class ReferenceCacheTests(unittest.TestCase):
    def setUp(self):
        work = owned_output_path("tests/.work")
        work.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=work)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for target, options in (
            ("src.paths.PROJECT_ROOT", {"new": self.root}),
            ("socket.socket.connect", {"side_effect": AssertionError("Network prohibited")}),
            ("src.data.polygon.get_polygon_api_key", {"side_effect": AssertionError("Secret lookup prohibited")}),
        ):
            guard = patch(target, **options)
            guard.start()
            self.addCleanup(guard.stop)
        self.source = self.root / FF3_SOURCE
        self.source.parent.mkdir(parents=True)
        self.source.write_text(HEADER + MONTHLY, encoding="utf-8")

    def test_cache_reuse_source_checksum_and_invalidation(self):
        original = self.source.read_bytes()
        first = load_ff3_monthly()
        report = read_json(FF3_REPORT)
        self.assertEqual(report["source_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(report["data_sha256"], hashlib.sha256((self.root / FF3_PARQUET).read_bytes()).hexdigest())
        self.assertEqual(report["coverage"]["row_count"], 2)
        self.assertEqual(report["transformation"]["publication_availability"], "unknown")
        with patch("src.data.reference.parse_ff3_monthly", side_effect=AssertionError("Cache should be reused")):
            self.assertEqual(load_ff3_monthly(), first)
        self.assertEqual(self.source.read_bytes(), original)
        self.source.write_text(HEADER + MONTHLY + "202403,1,2,3,4\n", encoding="utf-8")
        self.assertEqual(len(load_ff3_monthly()), 3)
        updated = read_json(FF3_REPORT)
        self.assertNotEqual(updated["source_sha256"], report["source_sha256"])
        self.assertEqual(updated["coverage"]["last_month_end"], "2024-03-31")

    def test_corrupt_cache_rebuild_and_invalid_source_preserves_cache(self):
        expected = load_ff3_monthly()
        parquet = self.root / FF3_PARQUET
        parquet.write_bytes(b"invalid parquet")
        self.assertEqual(load_ff3_monthly(), expected)
        repaired = parquet.read_bytes()
        report = (self.root / FF3_REPORT).read_bytes()
        self.source.write_text(HEADER + MONTHLY + "202404,1,2,3,4\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing FF3 month"):
            load_ff3_monthly()
        self.assertEqual(parquet.read_bytes(), repaired)
        self.assertEqual((self.root / FF3_REPORT).read_bytes(), report)

    def test_guarded_ff3_paths(self):
        with patch("src.data.reference.FF3_PARQUET", Path("../outside.parquet")):
            with self.assertRaises(ValueError):
                load_ff3_monthly()

    def test_spy_delegates_and_offline_gap_uses_market_cache(self):
        expected = MarketDataResult([], {"complete": True})
        with patch("src.data.reference.load_market_data", return_value=expected) as market:
            self.assertIs(load_spy_benchmark("2024-01-02", "2024-01-31", CONFIG), expected)
            market.assert_called_once_with(["SPY"], "2024-01-02", "2024-01-31", CONFIG)
        with self.assertRaises(MissingCoverageError) as error:
            load_spy_benchmark("2024-01-02", "2024-01-31")
        self.assertEqual(error.exception.gaps, {"SPY": [("2024-01-02", "2024-01-31")]})


if __name__ == "__main__":
    unittest.main()
