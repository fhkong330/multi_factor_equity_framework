import hashlib
import io
import os
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

import pyarrow as pa
import pyarrow.parquet as pq

from src.config import CONFIG, get_polygon_api_key
from src.data.http import HttpClient, NetworkDisabledError, ProviderError
from src.data.market import (PARQUET_SCHEMA, MissingCoverageError, load_local_data_if_available,
                             load_market_data, missing_intervals)
from src.data.polygon import download_ohlcv, merge_market_rows, parse_polygon_results
from src.data.storage import CacheValidationError, fingerprint, read_json, write_json, write_parquet
from src.data.universe import (load_universe, normalize_symbol, parse_sp500_table,
                               validate_universe)
from src.paths import PROJECT_ROOT, owned_output_path

HTML = '''<table><tr><th>Other</th></tr></table><table id="constituents">
<tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>CIK</th><th>Date added</th></tr>
<tr><td>BRK.B</td><td>Berkshire &amp; Co<sup>[1]</sup></td><td>Financials</td><td>000001</td><td>2010-01-01</td></tr>
<tr><td>AAPL</td><td>Apple</td><td>Information Technology</td><td>000002</td><td>1982-11-30</td></tr></table>'''


def bar(day="2022-01-03", close=102):
    # US midnight is 05:00 UTC in January, and is converted to session date.
    return {"t": int(datetime.fromisoformat(day + "T05:00:00+00:00").timestamp() * 1000),
            "o": 100, "h": 103, "l": 99, "c": close, "v": 500}


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if not self.responses:
            raise AssertionError("Unexpected provider request")
        return self.responses.pop(0)


def payload(*bars, **extra):
    return {"status": "OK", "adjusted": True, "results": list(bars), **extra}


class OfflineCase(unittest.TestCase):
    def setUp(self):
        # Every filesystem fixture remains under the integration project.
        parent = owned_output_path("tests/.work")
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.root_patch = patch("src.paths.PROJECT_ROOT", Path(self.temp.name))
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        # Even tests simulating enabled network must never reach a real transport.
        for target in ("src.data.http.open_request", "socket.create_connection", "socket.socket.connect"):
            guard = patch(target, side_effect=AssertionError("Real network prohibited in Task 4A tests"))
            guard.start()
            self.addCleanup(guard.stop)
        self.cfg = replace(CONFIG, allow_network=True, request_spacing_seconds=0)
        self.key = Mock(return_value="synthetic-test-key")

    def acquire(self, client, start="2022-01-03", end="2022-01-07", **kwargs):
        return load_market_data(["SPY"], start, end, self.cfg, client=client, key_provider=self.key, **kwargs)

    def test_wikipedia_parse_symbols_and_metadata(self):
        rows = parse_sp500_table(HTML)
        self.assertEqual(rows[0]["ticker"], "BRK.B")
        self.assertEqual(rows[0]["wikipedia_symbol"], "BRK.B")
        self.assertEqual(rows[0]["company_name"], "Berkshire & Co")
        self.assertEqual(rows[0]["metadata"]["CIK"], "000001")
        self.assertEqual(normalize_symbol(" spy "), "SPY")
        self.assertEqual(normalize_symbol("BRK.B"), "BRK.B")
        for invalid in ("", "../AAPL", "A/B"):
            with self.assertRaises(ValueError):
                normalize_symbol(invalid)

    def test_universe_rejects_missing_duplicate_and_wrong_table(self):
        rows = parse_sp500_table(HTML)
        with self.assertRaises(ValueError):
            validate_universe(rows + [rows[0]])
        with self.assertRaises(ValueError):
            validate_universe([{**rows[0], "ticker": ""}])
        with self.assertRaises(ValueError):
            validate_universe([{"company_name": "Missing symbol"}])
        with self.assertRaises(ValueError):
            parse_sp500_table("<table><tr><th>Other</th></tr></table>")

    def test_universe_cache_reuse_refresh_and_offline_error(self):
        client = FakeClient(HTML, HTML)
        first = load_universe(self.cfg, client=client)
        self.assertEqual(load_universe(CONFIG, client=client), first)
        self.assertEqual(len(client.calls), 1)
        refreshed = load_universe(self.cfg, refresh=True, client=client)
        self.assertEqual(len(client.calls), 2)
        self.assertIn("retrieved_at", refreshed)
        self.assertEqual(len(list(owned_output_path("datasets/reference").glob("sp500_*.json"))), 3)
        with self.assertRaises(NetworkDisabledError):
            load_universe(CONFIG, refresh=True, client=client)
        with self.assertRaises(NetworkDisabledError):
            load_universe(CONFIG, cache_dir="datasets/missing", client=client)

    def test_universe_corruption_requires_explicit_refresh(self):
        load_universe(self.cfg, client=FakeClient(HTML))
        write_json("datasets/reference/sp500_latest.json", {"snapshot": "../../escape.json"})
        with self.assertRaises(CacheValidationError):
            load_universe(CONFIG)

    def test_polygon_parse_timezone_and_adjustment_contract(self):
        row = parse_polygon_results([bar()], "SPY")[0]
        self.assertEqual(row["date"], date(2022, 1, 3))
        self.assertIsNone(row["adj_close"])
        self.assertEqual(row["close"], 102.0)
        with self.assertRaises(ProviderError):
            parse_polygon_results([{"t": 0}], "SPY")
        with self.assertRaises(ValueError):
            parse_polygon_results([bar(close=float("inf"))], "SPY")

    def test_polygon_pagination_and_duplicates(self):
        client = FakeClient(payload(bar(), next_url="https://api.polygon.io/v2/aggs/page?cursor=2"),
                            payload(bar(), bar("2022-01-04")))
        rows = download_ohlcv("SPY", date(2022, 1, 3), date(2022, 1, 7), self.cfg, client=client, key_provider=self.key)
        self.assertEqual(len(rows), 2)
        self.assertIn("adjusted=true", client.calls[0][0])
        self.assertEqual(client.calls[1][1]["headers"]["Authorization"], "Bearer synthetic-test-key")

    def test_polygon_errors_empty_evidence_and_host_gate(self):
        for response in ({"status": "ERROR", "error": "do not echo"}, {"status": "OK"},
                         payload(bar(), adjusted=False),
                         payload(bar(), next_url="https://evil.example/v2/aggs/page")):
            with self.assertRaises(ProviderError):
                download_ohlcv("SPY", date(2022, 1, 3), date(2022, 1, 7), self.cfg,
                               client=FakeClient(response), key_provider=self.key)
        empty = download_ohlcv("SPY", date(2022, 1, 3), date(2022, 1, 7), self.cfg,
                               client=FakeClient({"status": "OK", "resultsCount": 0}), key_provider=self.key)
        self.assertEqual(empty, [])
        with self.assertRaises(NetworkDisabledError):
            download_ohlcv("SPY", date(2022, 1, 3), date(2022, 1, 7), CONFIG, key_provider=self.key)

    def test_http_rate_limit_retry_and_auth_failure_sanitized(self):
        sleeps = []
        response = io.BytesIO(b'{"status":"OK"}')
        rate_limit = HTTPError("https://example.invalid?apiKey=hidden", 429, "secret", {"Retry-After": "2"}, None)
        with patch("src.data.http.open_request", side_effect=[rate_limit, response]) as opened:
            self.assertEqual(HttpClient(self.cfg, sleeper=sleeps.append).get("https://example.invalid")["status"], "OK")
            self.assertEqual(opened.call_count, 2)
        self.assertIn(2.0, sleeps)
        with patch("src.data.http.open_request", side_effect=HTTPError("private", 401, "secret", {}, None)) as opened:
            with self.assertRaisesRegex(ProviderError, "HTTP 401") as failure:
                HttpClient(self.cfg, sleeper=lambda _: None).get("https://example.invalid")
            self.assertNotIn("secret", str(failure.exception))
            self.assertEqual(opened.call_count, 1)

    def test_http_retry_exhaustion_and_disabled_network(self):
        with patch("src.data.http.open_request", side_effect=URLError("secret")) as opened:
            with self.assertRaises(ProviderError):
                HttpClient(self.cfg, sleeper=lambda _: None).get("https://example.invalid")
            self.assertEqual(opened.call_count, self.cfg.max_retries + 1)
        with self.assertRaises(NetworkDisabledError):
            HttpClient(CONFIG).get("https://example.invalid")

    def test_rate_limit_cap_and_invalid_json(self):
        with patch("src.data.http.open_request", side_effect=HTTPError("private", 429, "secret", {"Retry-After": "999"}, None)) as opened:
            with self.assertRaisesRegex(ProviderError, "retry delay exceeds"):
                HttpClient(self.cfg, sleeper=lambda _: None).get("https://example.invalid")
            self.assertEqual(opened.call_count, 1)
        with patch("src.data.http.open_request", return_value=io.BytesIO(b'not json')):
            with self.assertRaisesRegex(ProviderError, "invalid response"):
                HttpClient(self.cfg, sleeper=lambda _: None).get("https://example.invalid")

    def test_server_retry_and_unavailable_ticker(self):
        with patch("src.data.http.open_request", side_effect=[
            HTTPError("private", 503, "private", {}, None), io.BytesIO(b'{"status":"OK"}')
        ]) as opened:
            HttpClient(self.cfg, sleeper=lambda _: None).get("https://example.invalid")
            self.assertEqual(opened.call_count, 2)
        with patch("src.data.http.open_request", side_effect=HTTPError("private", 404, "private", {}, None)):
            with self.assertRaisesRegex(ProviderError, "HTTP 404"):
                self.acquire(HttpClient(self.cfg, sleeper=lambda _: None))
        self.assertIsNone(load_local_data_if_available("SPY"))

    def test_pagination_loop_or_limit_never_commits(self):
        for config in (self.cfg, replace(self.cfg, max_pages=1)):
            response = payload(bar(), next_url="https://api.polygon.io/v2/aggs/page?cursor=1")
            with self.assertRaises(ProviderError):
                load_market_data(["SPY"], "2022-01-03", "2022-01-07", config,
                                 client=FakeClient(response, response), key_provider=self.key)
            self.assertIsNone(load_local_data_if_available("SPY"))

    def test_full_cache_skips_download_and_credentials(self):
        self.acquire(FakeClient(payload(bar())))
        parquet = owned_output_path("datasets/raw/polygon_massive/split_adjusted/SPY.parquet")
        table = pq.ParquetFile(parquet).read()
        self.assertEqual(table.schema, PARQUET_SCHEMA)
        self.assertEqual(table.column("adj_close").to_pylist(), [None])
        manifest = read_json("datasets/raw/polygon_massive/split_adjusted/SPY.manifest.json")
        self.assertEqual(manifest["data_sha256"], hashlib.sha256(parquet.read_bytes()).hexdigest())
        self.assertFalse(parquet.with_suffix(".json").exists())
        self.key.reset_mock()
        result = load_market_data(["SPY"], "2022-01-03", "2022-01-07", CONFIG,
                                  client=FakeClient(), key_provider=self.key)
        self.assertTrue(result.coverage["complete"])
        self.key.assert_not_called()
        self.assertEqual(len(result.rows), 1)

    def test_incremental_dates_and_tickers(self):
        self.acquire(FakeClient(payload(bar())), end="2022-01-04")
        client = FakeClient(payload(bar("2022-01-05")))
        self.acquire(client)
        self.assertIn("/2022-01-05/2022-01-07", client.calls[0][0])
        self.assertEqual(len(client.calls), 1)
        client = FakeClient(payload(bar()))
        result = load_market_data(["AAPL", "SPY"], "2022-01-03", "2022-01-07", self.cfg,
                                  client=client, key_provider=self.key)
        self.assertEqual(len(client.calls), 1)
        self.assertIn("/AAPL/", client.calls[0][0])
        self.assertEqual({r["ticker"] for r in result.rows}, {"AAPL", "SPY"})
        rows, manifest = load_local_data_if_available("SPY")
        self.assertEqual([row["date"] for row in rows], [date(2022, 1, 3), date(2022, 1, 5)])
        self.assertEqual(manifest["data_format"], "parquet")
        self.assertEqual([receipt["row_count"] for receipt in manifest["checked_intervals"]], [1, 1])

    def test_legacy_cache_reused_and_upgraded_on_incremental_write(self):
        self.acquire(FakeClient(payload(bar())), end="2022-01-04")
        base = "datasets/raw/polygon_massive/split_adjusted/SPY"
        rows, manifest = load_local_data_if_available("SPY")
        owned_output_path(base + ".parquet").unlink()
        write_json(base + ".json", rows)
        manifest.pop("data_format")
        write_json(base + ".manifest.json", {**manifest, "schema_version": 1,
                                            "data_sha256": fingerprint(rows)})
        self.assertEqual(self.acquire(FakeClient(), end="2022-01-04").rows, rows)
        self.assertFalse(owned_output_path(base + ".parquet").exists())
        client = FakeClient(payload(bar("2022-01-05")))
        self.assertEqual(len(self.acquire(client).rows), 2)
        self.assertIn("/2022-01-05/2022-01-07", client.calls[0][0])
        self.assertEqual(load_local_data_if_available("SPY")[1]["schema_version"], 2)

    def test_offline_gap_reports_and_never_reads_key(self):
        with self.assertRaises(MissingCoverageError) as failure:
            load_market_data(["SPY"], "2022-01-03", "2022-01-07", CONFIG, key_provider=self.key)
        self.assertEqual(failure.exception.gaps["SPY"], [("2022-01-03", "2022-01-07")])
        self.key.assert_not_called()
        self.assertFalse(read_json("artifacts/reports/acquisition_coverage.json")["complete"])

    def test_checked_empty_and_holidays_not_inferred_from_rows(self):
        # Jan 1-2 weekend; Jan 17 MLK holiday. Checked intervals, not row counts.
        result = self.acquire(FakeClient(payload()), start="2022-01-01", end="2022-01-17")
        self.assertEqual(result.rows, [])
        cached = load_market_data(["SPY"], "2022-01-01", "2022-01-17", CONFIG, client=FakeClient())
        self.assertTrue(cached.coverage["complete"])
        self.assertEqual(cached.coverage["coverage"]["SPY"]["observation_status"], "checked_no_bars")
        self.assertEqual(missing_intervals(date(2022, 1, 1), date(2022, 1, 17), []),
                         [(date(2022, 1, 1), date(2022, 1, 17))])

    def test_duplicates_conflicts_and_cache_corruption(self):
        row = parse_polygon_results([bar()], "SPY")[0]
        self.assertEqual(len(merge_market_rows([row], [row])), 1)
        with self.assertRaises(ValueError):
            merge_market_rows([row], [{**row, "close": 999.0}])
        self.acquire(FakeClient(payload(bar())))
        owned_output_path("datasets/raw/polygon_massive/split_adjusted/SPY.parquet").write_bytes(b"corrupt")
        with self.assertRaises(CacheValidationError):
            load_local_data_if_available("SPY")

    def test_invalid_parquet_schema_even_with_matching_checksum(self):
        self.acquire(FakeClient(payload(bar())))
        base = "datasets/raw/polygon_massive/split_adjusted/SPY"
        table = pq.ParquetFile(owned_output_path(base + ".parquet")).read()
        checksum = write_parquet(base + ".parquet", table.drop(["adj_close"]))
        manifest = read_json(base + ".manifest.json")
        write_json(base + ".manifest.json", {**manifest, "data_sha256": checksum})
        with self.assertRaises(CacheValidationError):
            load_local_data_if_available("SPY")

    def test_manifest_setting_and_schema_validation(self):
        self.acquire(FakeClient(payload(bar())))
        path = "datasets/raw/polygon_massive/split_adjusted/SPY.manifest.json"
        manifest = read_json(path)
        for key, value in (("schema_version", 9), ("provider", "other"), ("adjusted", False)):
            write_json(path, {**manifest, key: value})
            with self.assertRaises(CacheValidationError):
                load_local_data_if_available("SPY")
        write_json(path, manifest)
        other = replace(CONFIG, provider_adjusted=False)
        self.assertIsNone(load_local_data_if_available("SPY", other))

    def test_failed_pagination_does_not_commit_coverage(self):
        with self.assertRaises(ProviderError):
            self.acquire(FakeClient(payload(bar(), next_url="https://api.polygon.io/v2/aggs/page?cursor=2"),
                                    {"status": "ERROR"}))
        self.assertIsNone(load_local_data_if_available("SPY"))

    def test_output_paths_block_escape_before_network(self):
        for value in ("../escape.json", str(PROJECT_ROOT.parent / "escape.json"), ".env", "src/config.json"):
            with self.assertRaises(ValueError):
                write_json(value, {})
        table = pa.Table.from_pylist([], schema=PARQUET_SCHEMA)
        for value in ("../escape.parquet", "src/escape.parquet", ".env"):
            with self.assertRaises(ValueError):
                write_parquet(value, table)
        client = FakeClient()
        with self.assertRaises(ValueError):
            self.acquire(client, storage_dir="../outside")
        self.assertEqual(client.calls, [])

    def test_output_symlink_escape(self):
        # Target is an integration-owned sibling of the isolated test root; never
        # create any external file. Some Windows accounts cannot create symlinks.
        import src.paths as paths
        link = paths.PROJECT_ROOT / "datasets"
        try:
            link.symlink_to(paths.PROJECT_ROOT.parent, target_is_directory=True)
        except OSError:
            self.skipTest("Windows symlink creation is unavailable to this account")
        try:
            with self.assertRaises(ValueError):
                write_json("datasets/escape.json", {})
        finally:
            link.unlink()

    def test_dotenv_is_lazy_process_first_and_mocked_only(self):
        fake = types.ModuleType("dotenv")
        fake.load_dotenv = Mock(side_effect=lambda **_: os.environ.setdefault("POLYGON_API_KEY", "fixture-dotenv"))
        with patch.dict(sys.modules, {"dotenv": fake}), patch.dict(os.environ, {"POLYGON_API_KEY": "fixture-env"}, clear=True):
            self.assertEqual(get_polygon_api_key(), "fixture-env")
            fake.load_dotenv.assert_not_called()
        with patch.dict(sys.modules, {"dotenv": fake}), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_polygon_api_key(), "fixture-dotenv")
            self.assertFalse(fake.load_dotenv.call_args.kwargs["override"])
            self.assertFalse(fake.load_dotenv.call_args.kwargs["interpolate"])
            self.assertEqual(fake.load_dotenv.call_args.kwargs["dotenv_path"].name, ".env")
        # The actual dotenv function is never invoked, and no .env is opened.


if __name__ == "__main__":
    unittest.main()
