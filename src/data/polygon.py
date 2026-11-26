"""Daily Polygon/Massive aggregates, with explicit adjustment provenance."""
import math
from datetime import date, datetime, timezone
from itertools import chain
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

from ..config import CONFIG, ResearchConfig, get_polygon_api_key
from ..contracts import MARKET_COLUMNS, MarketRow
from .http import HttpClient, NetworkDisabledError, ProviderError
from .universe import normalize_symbol


_MARKET_FIELDS = frozenset(MARKET_COLUMNS)
_NUMERIC_FIELDS = MARKET_COLUMNS[2:]


def _validate_market_row(row: MarketRow) -> None:
    if row.keys() != _MARKET_FIELDS or type(row["date"]) is not date:
        raise ValueError("Market schema/type mismatch.")
    for column in _NUMERIC_FIELDS:
        value = row[column]
        if value is not None and (type(value) not in (float, int) or not math.isfinite(value)):
            raise ValueError("Market observations must be finite numeric values or null.")


def validate_market_rows(rows: list[MarketRow], *, ticker: str | None = None) -> None:
    seen = set()
    previous = None
    for row in rows:
        _validate_market_row(row)
        if ticker is not None:
            if row["ticker"] != ticker or row["adj_close"] is not None:
                raise ValueError("Market rows do not match provider/ticker contract.")
            if previous is not None and row["date"] <= previous:
                raise ValueError("Ticker dates must be unique and ordered.")
            previous = row["date"]
            continue
        if normalize_symbol(row["ticker"]) != row["ticker"]:
            raise ValueError("Noncanonical market ticker.")
        key = row["date"], row["ticker"]
        if key in seen:
            raise ValueError("Duplicate market (date,ticker) key.")
        seen.add(key)


def parse_polygon_results(results: list[dict], ticker: str) -> list[MarketRow]:
    ticker = normalize_symbol(ticker)
    exchange_zone = ZoneInfo("America/New_York")
    rows = []
    for bar in results:
        try:
            day = datetime.fromtimestamp(bar["t"] / 1000, timezone.utc).astimezone(exchange_zone).date()
            row = {"date": day, "ticker": ticker, "adj_close": None}
            for field, provider_field in (("open", "o"), ("high", "h"), ("low", "l"), ("close", "c"), ("volume", "v")):
                value = bar[provider_field]
                if isinstance(value, bool):
                    raise ValueError("Boolean is not a price/volume.")
                row[field] = float(value) if value is not None else None
            rows.append(row)
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            raise ProviderError("Malformed aggregate bar; no coverage recorded.") from None
    # Deduplicate identical pagination overlap, reject conflicting observations.
    return merge_market_rows([], rows)


def merge_market_rows(existing: list[MarketRow], incoming: list[MarketRow], *,
                      validated: bool = False, expected_ticker: str | None = None) -> list[MarketRow]:
    merged = {}
    tickers = set()
    for row in chain(existing, incoming):
        if not validated:
            _validate_market_row(row)
            ticker = row["ticker"]
            if expected_ticker is not None:
                if ticker != expected_ticker or row["adj_close"] is not None:
                    raise ValueError("Market rows do not match provider/ticker contract.")
            elif ticker not in tickers:
                if normalize_symbol(ticker) != ticker:
                    raise ValueError("Noncanonical market ticker.")
                tickers.add(ticker)
        key = row["date"], row["ticker"]
        if key in merged and merged[key] != row:
            raise ValueError("Conflicting duplicate market key; explicit refresh/revision policy required.")
        merged[key] = row
    return [merged[key] for key in sorted(merged)]


def _safe_provider_url(url: str, config: ResearchConfig) -> str:
    parts = urlsplit(url)
    expected = urlsplit(config.provider_base_url)
    if (expected.scheme != "https" or expected.hostname not in {"api.polygon.io", "api.massive.com"}
            or parts.scheme != "https" or parts.netloc != expected.netloc
            or parts.username or parts.password or not parts.path.startswith("/v2/aggs/")):
        raise ProviderError("Untrusted provider URL; request blocked.")
    # Pagination links never persist credentials or supply their own auth.
    query = [(k, v) for k, v in parse_qsl(parts.query) if k.lower() != "apikey"]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def download_ohlcv(ticker: str, start_date: date, end_date: date,
                   config: ResearchConfig = CONFIG, *, client=None, key_provider=None) -> list[MarketRow]:
    """Return a fully checked inclusive interval or raise; never partial success.

    Provider adjusted aggregates are split-adjusted, not dividend total returns.
    No independent adjusted-close series is returned: adj_close stays null.
    """
    if not config.allow_network:
        raise NetworkDisabledError("OHLCV acquisition requires explicitly enabled network access.")
    if config.data_provider != "polygon_massive" or start_date > end_date:
        raise ValueError("Unsupported provider or invalid date interval.")
    ticker = normalize_symbol(ticker)
    url = f"{config.provider_base_url}/v2/aggs/ticker/{quote(ticker, safe='')}/range/1/day/{start_date}/{end_date}"
    url += "?" + urlencode({"adjusted": str(config.provider_adjusted).lower(), "sort": "asc", "limit": 50000})
    url = _safe_provider_url(url, config)
    key = (key_provider or (lambda: get_polygon_api_key(config)))()
    if not key:
        raise ProviderError("POLYGON_API_KEY is not configured; no coverage recorded.")
    transport = client or HttpClient(config)
    rows, visited = [], set()
    for _ in range(config.max_pages):
        url = _safe_provider_url(url, config)
        if url in visited:
            raise ProviderError("Pagination loop detected; no coverage recorded.")
        visited.add(url)
        payload = transport.get(url, headers={"Authorization": f"Bearer {key}"})
        if not isinstance(payload, dict) or payload.get("status") not in {"OK", "DELAYED"}:
            raise ProviderError("Provider rejected the request; no coverage recorded.")
        if "adjusted" in payload and payload["adjusted"] is not config.provider_adjusted:
            raise ProviderError("Provider adjustment settings do not match the request.")
        results = payload.get("results")
        if results is None and (payload.get("resultsCount") == 0 or payload.get("queryCount") == 0):
            results = []
        if not isinstance(results, list):
            raise ProviderError("Provider omitted result/empty-response evidence; no coverage recorded.")
        batch = parse_polygon_results(results, ticker)
        if any(not start_date <= row["date"] <= end_date for row in batch):
            raise ProviderError("Provider bar lies outside the requested interval.")
        next_url = payload.get("next_url")
        if not next_url:
            if not rows:
                return batch
            rows.extend(batch)
            return merge_market_rows([], rows, validated=True)
        if not isinstance(next_url, str):
            raise ProviderError("Malformed pagination link.")
        rows.extend(batch)
        url = next_url
    raise ProviderError("Pagination limit exceeded; no coverage recorded.")
