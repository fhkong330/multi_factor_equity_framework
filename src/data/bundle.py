"""Offline Data Module entry point and provenance for downstream research."""
from dataclasses import dataclass, replace
from datetime import date

from ..calendar import ExchangeCalendar, MonthlyRebalance, monthly_rebalance_schedule
from ..config import CONFIG, ResearchConfig
from ..contracts import FF3Row
from ..paths import DATA_BUNDLE_REPORT, FF3_REPORT, owned_output_path
from .market import MarketDataResult, load_market_data
from .processed import ProcessedMarketData, process_market_data
from .processing import SPLIT_ADJUSTED
from .reference import load_ff3_monthly, load_spy_benchmark
from .storage import fingerprint, read_json, write_json
from .universe import load_universe, validate_universe

SURVIVORSHIP_WARNING = (
    "Current S&P 500 constituents introduce survivorship and membership bias in historical research."
)


@dataclass
class DataBundle:
    universe: dict
    raw_market: MarketDataResult
    benchmark: MarketDataResult
    processed: ProcessedMarketData
    ff3: list[FF3Row]
    sessions: tuple[date, ...]
    rebalances: tuple[MonthlyRebalance, ...]
    provenance: dict


def _check_market(result, tickers, config, start, end):
    if not result.coverage["complete"] or result.coverage.get("gaps"):
        raise ValueError("Market result contains unchecked acquisition intervals.")
    if (result.coverage["requested_start"], result.coverage["requested_end"]) != (start, end):
        raise ValueError("Market coverage dates do not match the bundle request.")
    if set(result.source_manifests) != tickers:
        raise ValueError("Market source manifests do not match the requested tickers.")
    for ticker, manifest in result.source_manifests.items():
        if (manifest["ticker"] != ticker or manifest["provider"] != config.data_provider
                or manifest["provider_base_url"] != config.provider_base_url
                or manifest["adjusted"] is not True):
            raise ValueError(f"Incompatible market price provenance for {ticker}.")
    if any(row["ticker"] not in tickers or not start <= row["date"] <= end
           or row["adj_close"] is not None for row in result.rows):
        raise ValueError("Raw market rows do not match the bundle ticker, date or price-basis contract.")


def load_data_bundle(config: ResearchConfig = CONFIG, *, start: date | None = None,
                     end: date | None = None, sample_universe: dict | None = None) -> DataBundle:
    """Build the research data bundle from local inputs and reusable caches."""
    if config.allow_network:
        raise ValueError("The Data Bundle entry point requires allow_network=False.")
    if config.provider_adjusted is not True or config.rebalance_frequency != "monthly":
        raise ValueError("The Data Bundle requires split-adjusted prices and monthly signals.")
    report_path = (DATA_BUNDLE_REPORT if sample_universe is None
                   else DATA_BUNDLE_REPORT.with_name("sample_data_bundle.json"))
    owned_output_path(report_path)
    start = start if start is not None else date.fromisoformat(config.historical_start)
    end = end if end is not None else date.fromisoformat(config.historical_end)
    calendar = ExchangeCalendar(config)
    sessions = calendar.sessions(start, end)
    if not sessions:
        raise ValueError("The requested window contains no NYSE sessions.")
    rebalances = monthly_rebalance_schedule(sessions, end)
    # Always read local raw caches. The caller may still force reprocessing.
    local = replace(config, prefer_local_cache=True)
    if sample_universe is None:
        universe = load_universe(local)
        universe_limitation = SURVIVORSHIP_WARNING
    else:
        universe = sample_universe
        if (universe.get("source") != "manual_verification_sample"
                or universe.get("current_constituents") is not False):
            raise ValueError("The sample universe must be labeled as a manual verification sample.")
        validate_universe(universe["records"])
        if fingerprint(universe["records"]) != universe["records_sha256"]:
            raise ValueError("Sample universe checksum mismatch.")
        universe_limitation = "Manually selected verification tickers do not represent the S&P 500."
    tickers = {record["ticker"] for record in universe["records"]}
    if "SPY" in tickers:
        raise ValueError("The constituent snapshot overlaps the SPY benchmark.")
    raw = load_market_data(universe, sessions[0], sessions[-1], local)
    benchmark = load_spy_benchmark(sessions[0], sessions[-1], local,
                                   report_path="artifacts/reports/spy_acquisition_coverage.json")
    _check_market(raw, tickers, local, sessions[0], sessions[-1])
    _check_market(benchmark, {"SPY"}, local, sessions[0], sessions[-1])
    if not raw.rows or not benchmark.rows:
        raise ValueError("Stock and SPY caches must each contain observed bars in the requested window.")

    ff3 = [row for row in load_ff3_monthly() if start <= row["date"] <= end]
    ff3_report = read_json(FF3_REPORT)
    observed_months = {(row["date"].year, row["date"].month) for row in ff3}
    missing_months = [(entry.signal_date.year, entry.signal_date.month) for entry in rebalances
                      if (entry.signal_date.year, entry.signal_date.month) not in observed_months]
    if missing_months:
        months = ", ".join(f"{year:04d}-{month:02d}" for year, month in missing_months)
        raise ValueError(f"Local FF3 is missing observation months required by the bundle: {months}.")

    source_manifests = {**raw.source_manifests, **benchmark.source_manifests}
    observations = sorted(raw.rows + benchmark.rows, key=lambda row: (row["date"], row["ticker"]))
    processed = process_market_data(observations, sessions, source_manifests=source_manifests, config=config)
    if set(processed.manifest["price_basis_by_ticker"].values()) != {SPLIT_ADJUSTED}:
        raise ValueError("Processed bundle prices are not consistently split-adjusted.")
    provenance = {
        "schema_version": 1,
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "calendar": calendar.identity,
        "sessions": [session.isoformat() for session in sessions],
        "sessions_sha256": fingerprint(sessions),
        "rebalance_policy": "last_nyse_session_of_completed_calendar_month_after_close",
        "execution_policy": "unresolved",
        "rebalances": [{"signal_date": row.signal_date.isoformat(), "execution_date": None}
                       for row in rebalances],
        "universe": {key: universe[key] for key in ("source", "retrieved_at", "records_sha256")},
        "universe_limitation": universe_limitation,
        "provider": config.data_provider,
        "provider_base_url": config.provider_base_url,
        "adjusted": True,
        "market_source_sha256": {ticker: manifest["data_sha256"]
                                 for ticker, manifest in source_manifests.items()},
        "checked_without_bars": [ticker for ticker, info in raw.coverage["coverage"].items()
                                 if info["observation_status"] == "checked_no_bars"],
        "ff3": ff3_report,
        "ff3_bundle_coverage": {
            "row_count": len(ff3),
            "first_date": ff3[0]["date"].isoformat() if ff3 else None,
            "last_date": ff3[-1]["date"].isoformat() if ff3 else None,
        },
        "processed": processed.manifest,
    }
    write_json(report_path, provenance)
    return DataBundle(universe, raw, benchmark, processed, ff3, sessions, rebalances, provenance)
