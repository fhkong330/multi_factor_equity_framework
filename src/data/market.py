"""Local-first per-ticker snapshots and checked-interval coverage manifests."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from operator import itemgetter
from zoneinfo import ZoneInfo

import pyarrow as pa

from ..config import CONFIG, ResearchConfig
from ..contracts import MARKET_COLUMNS, MarketRow
from ..paths import owned_output_path
from .http import AcquisitionError
from .polygon import download_ohlcv, merge_market_rows, validate_market_rows
from .storage import (CacheValidationError, fingerprint, read_json, read_parquet,
                      utc_now, validate_timestamp, write_json, write_parquet)
from .universe import normalize_symbol

SCHEMA_VERSION = 2
_DATE = itemgetter("date")
PARQUET_SCHEMA = pa.schema([
    pa.field("date", pa.date32(), nullable=False),
    pa.field("ticker", pa.string(), nullable=False),
    *(pa.field(column, pa.float64()) for column in MARKET_COLUMNS[2:]),
])


def _row_bounds(rows, lo, hi):
    return bisect_left(rows, lo, key=_DATE), bisect_right(rows, hi, key=_DATE)


def _validate_checks(rows, checks, *, recount=False):
    """Count rows by binary search and check provenance against interval union."""
    if not isinstance(checks, list):
        raise ValueError("Checked intervals must be a list.")
    intervals = []
    for check in checks:
        lo, hi = date.fromisoformat(check["start"]), date.fromisoformat(check["end"])
        validate_timestamp(check["retrieved_at"])
        left, right = _row_bounds(rows, lo, hi)
        count = right - left
        if lo > hi or check["status"] not in {"checked_empty", "checked_data"}:
            raise ValueError("Invalid checked coverage.")
        if (check["status"] == "checked_empty") != (count == 0):
            if recount and check["status"] == "checked_empty":
                raise CacheValidationError("New data contradicts a checked-empty interval; revision policy required.")
            raise ValueError("Empty coverage mismatch.")
        if recount:
            check["row_count"] = count
        elif check["row_count"] != count:
            raise ValueError("Invalid checked coverage count.")
        intervals.append((left, right))
    # Union overlapping receipts in index space so overlap never double counts.
    covered_through = 0
    for left, right in sorted(intervals):
        if left > covered_through:
            break
        covered_through = max(covered_through, right)
    if covered_through != len(rows):
        raise ValueError("Market row has no provider-check provenance.")


class MissingCoverageError(AcquisitionError):
    def __init__(self, gaps):
        self.gaps = gaps
        super().__init__(f"Network disabled; unchecked coverage: {gaps}")


@dataclass
class MarketDataResult:
    rows: list[MarketRow]
    coverage: dict
    source_manifests: dict[str, dict] = field(default_factory=dict)
    # Coverage complete means provider-checked, not one valid bar per session.


def _paths(ticker, config, storage_dir):
    if config.data_provider != "polygon_massive":
        raise ValueError("Unsupported market-data provider.")
    normalize_symbol(ticker)
    mode = "split_adjusted" if config.provider_adjusted else "unadjusted"
    base = f"{storage_dir}/{config.data_provider}/{mode}/{ticker}"
    return base + ".parquet", base + ".manifest.json"


def missing_intervals(start: date, end: date, checked: list[dict]) -> list[tuple[date, date]]:
    """Subtract successful inclusive queries, not inferred daily bar counts.

    An interval query covers non-session dates too; weekends/holidays do not
    become gaps just because no bars exist. Unqueried intervals stay unknown.
    """
    cursor, missing = start, []
    for lo, hi in sorted((date.fromisoformat(x["start"]), date.fromisoformat(x["end"])) for x in checked):
        if hi < cursor:
            continue
        if lo > end:
            break
        if lo > cursor:
            missing.append((cursor, min(end, lo - timedelta(days=1))))
        cursor = max(cursor, hi + timedelta(days=1))
        if cursor > end:
            break
    if cursor <= end:
        missing.append((cursor, end))
    return missing


def load_local_data_if_available(ticker: str, config: ResearchConfig = CONFIG, *,
                                 storage_dir: str = "datasets/raw") -> tuple[list[MarketRow], dict] | None:
    ticker = normalize_symbol(ticker)
    data_path, manifest_path = _paths(ticker, config, storage_dir)
    legacy_path = data_path.removesuffix(".parquet") + ".json"
    parquet_present = owned_output_path(data_path).exists()
    legacy_present = not parquet_present and owned_output_path(legacy_path).exists()
    present = [parquet_present or legacy_present, owned_output_path(manifest_path).exists()]
    if not any(present):
        return None
    if not all(present):
        raise CacheValidationError("Incomplete market cache pair; explicit repair required.")
    try:
        manifest = read_json(manifest_path)
        expected = {"schema_version": 1 if legacy_present else SCHEMA_VERSION, "provider": config.data_provider,
                    "provider_base_url": config.provider_base_url,
                    "adjusted": config.provider_adjusted, "ticker": ticker,
                    "columns": list(MARKET_COLUMNS), "adj_close_policy": "not_supplied_null"}
        if any(manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("Manifest settings mismatch.")
        if not legacy_present and manifest.get("data_format") != "parquet":
            raise ValueError("Market storage format mismatch.")
        if legacy_present:
            serialized = read_json(legacy_path)
            if fingerprint(serialized) != manifest["data_sha256"]:
                raise ValueError("Market checksum mismatch.")
            rows = [{**r, "date": date.fromisoformat(r["date"])} for r in serialized]
        else:
            table = read_parquet(data_path, manifest["data_sha256"])
            if table.schema != PARQUET_SCHEMA or table.num_rows != manifest["row_count"]:
                raise ValueError("Parquet schema or row count mismatch.")
            rows = table.to_pylist()
        validate_market_rows(rows, ticker=ticker)
        if manifest["row_count"] != len(rows):
            raise ValueError("Market manifest/data mismatch.")
        checks = manifest["checked_intervals"]
        _validate_checks(rows, checks)
        return rows, manifest
    except (ValueError, TypeError, KeyError, OSError, pa.ArrowException):
        raise CacheValidationError("Market cache failed schema, settings, coverage or checksum validation.") from None


def save_market_data(ticker: str, rows: list[MarketRow], checks: list[dict],
                     config: ResearchConfig = CONFIG, *, storage_dir: str = "datasets/raw") -> dict:
    ticker = normalize_symbol(ticker)
    rows = merge_market_rows([], rows, expected_ticker=ticker)
    return _save_validated_market_data(ticker, rows, checks, config, storage_dir)


def _save_validated_market_data(ticker, rows, checks, config, storage_dir, *, recount=False):
    _validate_checks(rows, checks, recount=recount)
    manifest = {"schema_version": SCHEMA_VERSION, "provider": config.data_provider,
                "provider_base_url": config.provider_base_url, "ticker": ticker,
                "adjusted": config.provider_adjusted, "columns": list(MARKET_COLUMNS),
                "adj_close_policy": "not_supplied_null", "row_count": len(rows),
                "data_format": "parquet", "checked_intervals": checks,
                "updated_at": utc_now(), "coverage_semantics": "successful_inclusive_provider_queries",
                "observed_first": rows[0]["date"] if rows else None,
                "observed_last": rows[-1]["date"] if rows else None}
    data_path, manifest_path = _paths(ticker, config, storage_dir)
    # Atomic per file; a crash between writes is detected by checksum/pair checks.
    table = pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA)
    manifest["data_sha256"] = write_parquet(data_path, table)
    write_json(manifest_path, manifest)
    return manifest


def load_market_data(universe, start_date=None, end_date=None, config: ResearchConfig = CONFIG, *,
                     client=None, key_provider=None, storage_dir: str = "datasets/raw",
                     report_path: str = "artifacts/reports/acquisition_coverage.json") -> MarketDataResult:
    """Universe is a ticker iterable or the independent universe snapshot dict.

    No API key lookup occurs on a full cache hit or on an offline gap. Successful
    empty queries are cached, but never imply a listing/delisting date or bar quality.
    """
    start = date.fromisoformat(start_date or config.historical_start) if not isinstance(start_date, date) else start_date
    end = date.fromisoformat(end_date or config.historical_end) if not isinstance(end_date, date) else end_date
    if start > end or end >= datetime.now(ZoneInfo("America/New_York")).date():
        raise ValueError("Request must be ordered and restricted to completed historical dates.")
    if isinstance(universe, dict):
        tickers = [r["ticker"] for r in universe["records"]]
        universe_hash = universe.get("records_sha256")
    else:
        if isinstance(universe, str):
            raise ValueError("Universe must be an iterable of tickers, not a single string.")
        tickers, universe_hash = list(universe), None
    tickers = [normalize_symbol(t) for t in tickers]
    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError("Request must contain unique, nonempty tickers.")
    # Validate output routes before allowing any provider calls.
    owned_output_path(report_path)
    states, gaps = {}, {}
    for ticker in sorted(tickers):
        local = load_local_data_if_available(ticker, config, storage_dir=storage_dir)
        rows, manifest = local or ([], {"checked_intervals": []})
        checks = manifest["checked_intervals"]
        missing = missing_intervals(start, end, checks) if config.prefer_local_cache else [(start, end)]
        states[ticker] = rows, manifest, missing
        if missing:
            gaps[ticker] = [(a.isoformat(), b.isoformat()) for a, b in missing]
    report = {"requested_start": start, "requested_end": end, "provider": config.data_provider,
              "adjusted": config.provider_adjusted, "created_at": utc_now(), "gaps": gaps,
              "universe_sha256": universe_hash, "coverage": {}, "complete": not gaps}
    if gaps and not config.allow_network:
        write_json(report_path, report)
        raise MissingCoverageError(gaps)
    all_rows = []
    source_manifests = {}
    for ticker, (rows, manifest, missing) in states.items():
        checks = [dict(check) for check in manifest["checked_intervals"]]
        try:
            incoming = []
            for lo, hi in missing:
                downloaded = download_ohlcv(ticker, lo, hi, config, client=client, key_provider=key_provider)
                incoming.extend(downloaded)
                checks.append({"start": lo.isoformat(), "end": hi.isoformat(),
                               "retrieved_at": utc_now(), "row_count": len(downloaded),
                               "status": "checked_data" if downloaded else "checked_empty"})
            if missing:
                rows = merge_market_rows(rows, incoming, validated=True)
                manifest = _save_validated_market_data(ticker, rows, checks, config, storage_dir, recount=True)
        except (AcquisitionError, ValueError):
            report["complete"] = False
            report["failed_ticker"] = ticker
            write_json(report_path, report)
            raise
        left, right = _row_bounds(rows, start, end)
        subset = rows[left:right]
        all_rows.extend(subset)
        source_manifests[ticker] = manifest
        report["gaps"].pop(ticker, None)
        report["coverage"][ticker] = {"checked_intervals": checks, "observed_rows": len(subset),
                                      "observation_status": "bars_present" if subset else "checked_no_bars"}
    report["complete"] = True
    write_json(report_path, report)
    return MarketDataResult(sorted(all_rows, key=lambda r: (r["date"], r["ticker"])), report, source_manifests)
