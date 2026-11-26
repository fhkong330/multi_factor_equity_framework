"""Offline processing and checksum-validated Parquet cache."""
import hashlib
import json
from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite

import pyarrow as pa

from ..config import CONFIG, ResearchConfig
from ..contracts import DailyReturnRow, HistoricalEligibilityRow, MarketRow
from ..paths import MARKET_QUALITY_REPORT, PROCESSED_MARKET, owned_output_path
from .market import PARQUET_SCHEMA, load_local_data_if_available, missing_intervals
from .processing import (MarketQualityError, apply_price_basis, build_historical_eligibility,
                         calculate_daily_returns, clean_market_data, invalid_market_keys,
                         previous_sessions, price_basis_by_ticker, return_diagnostics,
                         validate_market_data)
from .storage import fingerprint, read_json, read_parquet, utc_now, write_json, write_parquet
from .universe import normalize_symbol

_SCHEMAS = {
    "market": PARQUET_SCHEMA,
    "daily_returns": pa.schema([
        pa.field("date", pa.date32(), nullable=False),
        pa.field("ticker", pa.string(), nullable=False),
        pa.field("previous_session", pa.date32()),
        pa.field("return_value", pa.float64()),
    ]),
    "eligibility": pa.schema([
        pa.field("date", pa.date32(), nullable=False),
        pa.field("ticker", pa.string(), nullable=False),
        pa.field("eligible", pa.bool_(), nullable=False),
        pa.field("valid_observations", pa.int64(), nullable=False),
        pa.field("reasons", pa.list_(pa.string()), nullable=False),
    ]),
}


@dataclass
class ProcessedMarketData:
    market: list[MarketRow]
    daily_returns: list[DailyReturnRow]
    eligibility: list[HistoricalEligibilityRow]
    quality: dict
    manifest: dict


def _settings(config):
    settings = {
        "eligibility_min_observations": config.eligibility_min_observations,
        "eligibility_min_price": config.eligibility_min_price,
        "eligibility_min_volume": config.eligibility_min_volume,
        "suspicious_daily_return": config.suspicious_daily_return,
    }
    minimum = settings["eligibility_min_observations"]
    if type(minimum) is not int or minimum < 1:
        raise ValueError("Minimum history must be a positive integer.")
    if any(type(value) not in (int, float) or not isfinite(value) or value < 0
           for value in settings.values()) or config.suspicious_daily_return <= 0:
        raise ValueError("Processing thresholds must be finite and nonnegative, with a positive move threshold.")
    return settings


def _input_hash(rows):
    # JSON is used only as a deterministic hash encoding. Preserve nonfinite
    # values here so invalid observations can be diagnosed and stored in Parquet.
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"),
                         default=date.isoformat, allow_nan=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_processed(expected) -> ProcessedMarketData | None:
    try:
        manifest = read_json(PROCESSED_MARKET / "manifest.json")
        if any(manifest.get(key) != value for key, value in expected.items()):
            return None
        quality = read_json(MARKET_QUALITY_REPORT)
        if fingerprint(quality) != manifest["quality_sha256"]:
            return None
        datasets = {}
        for name, schema in _SCHEMAS.items():
            table = read_parquet(PROCESSED_MARKET / f"{name}.parquet", manifest["data_sha256"][name])
            if table.schema != schema or table.num_rows != manifest["coverage"]["row_count"]:
                return None
            datasets[name] = table.to_pylist()
        return ProcessedMarketData(**datasets, quality=quality, manifest=manifest)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, pa.ArrowException):
        return None


def process_market_data(rows: Sequence[Mapping], sessions: Sequence[date], *,
                        source_manifests: Mapping[str, Mapping], config: ResearchConfig = CONFIG
                        ) -> ProcessedMarketData:
    """Process acquired rows or reuse a matching cache without network access."""
    owned_output_path(PROCESSED_MARKET)
    owned_output_path(MARKET_QUALITY_REPORT)
    session_index = previous_sessions(sessions)
    settings = _settings(config)
    cleaned = clean_market_data(rows)
    if not cleaned:
        raise ValueError("Market processing requires at least one observation.")
    basis = price_basis_by_ticker({row["ticker"] for row in cleaned}, source_manifests)
    provenance = {
        ticker: {key: source_manifests.get(ticker, {}).get(key)
                 for key in ("ticker", "provider", "adjusted", "data_sha256")}
        for ticker in basis
    }
    try:
        source_hash = _input_hash(cleaned)
    except TypeError:
        # Diagnose unsupported values before reporting a fingerprint failure.
        issues = validate_market_data(cleaned, session_index)
        raise MarketQualityError(issues) from None
    expected = {
        "schema_version": 1,
        "input_sha256": source_hash,
        "sessions_sha256": fingerprint(list(sessions)),
        "source_manifests": provenance,
        "configuration": settings,
        "price_basis_by_ticker": basis,
        "return_frequency": "one_exchange_session",
        "return_definition": "realized_close_to_close_simple_price_return",
        "cash_dividends_included": False,
        "eligibility_available": "after_session_close",
    }
    if config.prefer_local_cache:
        cached = _load_processed(expected)
        if cached is not None:
            return cached

    issues = validate_market_data(cleaned, session_index)
    if any(issue["handling"] == "reject_batch" for issue in issues):
        raise MarketQualityError(issues)
    invalid = invalid_market_keys(issues)
    market = apply_price_basis(sorted(cleaned, key=lambda row: (row["date"], row["ticker"])), basis)
    daily_returns = calculate_daily_returns(market, session_index, basis, invalid, diagnostics=issues)
    issues.extend(return_diagnostics(daily_returns, config.suspicious_daily_return))
    eligibility = build_historical_eligibility(market, basis, invalid, config, sessions=session_index)
    coverage = {
        "row_count": len(market),
        "first_date": market[0]["date"].isoformat(),
        "last_date": market[-1]["date"].isoformat(),
        "tickers": sorted(basis),
        "session_count": len(sessions),
        "first_session": sessions[0].isoformat(),
        "last_session": sessions[-1].isoformat(),
    }
    quality = {
        "coverage": coverage,
        "price_basis_by_ticker": basis,
        "invalid_observations": len(invalid),
        "missing_daily_returns": sum(row["return_value"] is None for row in daily_returns),
        "ineligible_observations": sum(not row["eligible"] for row in eligibility),
        "issue_counts": dict(Counter(issue["code"] for issue in issues)),
        "issues": issues,
    }
    datasets = {"market": market, "daily_returns": daily_returns, "eligibility": eligibility}
    checksums = {
        name: write_parquet(PROCESSED_MARKET / f"{name}.parquet", pa.Table.from_pylist(dataset, schema=_SCHEMAS[name]))
        for name, dataset in datasets.items()
    }
    manifest = {**expected, "coverage": coverage, "data_sha256": checksums,
                "quality_sha256": fingerprint(quality), "processed_at": utc_now()}
    write_json(MARKET_QUALITY_REPORT, quality)
    write_json(PROCESSED_MARKET / "manifest.json", manifest)
    return ProcessedMarketData(**datasets, quality=quality, manifest=manifest)


def process_cached_market_data(tickers: Sequence[str], sessions: Sequence[date],
                               config: ResearchConfig = CONFIG) -> ProcessedMarketData:
    """Read only validated acquisition caches over the supplied session window."""
    previous_sessions(sessions)
    rows, manifests = [], {}
    for symbol in tickers:
        ticker = normalize_symbol(symbol)
        if ticker in manifests:
            raise ValueError(f"Duplicate processing ticker {ticker}.")
        local = load_local_data_if_available(ticker, config)
        if local is None:
            raise ValueError(f"No local acquisition cache for {ticker}.")
        observations, manifests[ticker] = local
        for start, end in missing_intervals(sessions[0], sessions[-1], manifests[ticker]["checked_intervals"]):
            index = bisect_left(sessions, start)
            if index < len(sessions) and sessions[index] <= end:
                raise ValueError(f"Unchecked acquisition coverage for {ticker}: {start} to {end}.")
        rows.extend(row for row in observations if sessions[0] <= row["date"] <= sessions[-1])
    rows.sort(key=lambda row: (row["date"], row["ticker"]))
    return process_market_data(rows, sessions, source_manifests=manifests, config=config)
