"""Canonical normalization, diagnostics and causal per-session calculations."""
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from math import isfinite

from ..config import CONFIG, ResearchConfig
from ..contracts import DailyReturnRow, HistoricalEligibilityRow, MARKET_COLUMNS, MarketRow
from .universe import normalize_symbol

SPLIT_ADJUSTED = "polygon_split_adjusted_close_alias"
UNAPPROVED = "unapproved_price_basis"


def _issue(row, code, severity, handling, **details):
    day = row.get("date")
    return {"date": day.isoformat() if isinstance(day, date) else str(day),
            "ticker": str(row.get("ticker")), "code": code,
            "severity": severity, "handling": handling, **details}


class MarketQualityError(ValueError):
    """A structural problem prevents an unambiguous canonical dataset."""

    def __init__(self, issues):
        self.issues = issues
        super().__init__(f"Market data has {len(issues)} blocking structural issue(s).")


def clean_market_data(rows: Sequence[Mapping]) -> list[MarketRow]:
    """Normalize ISO session dates and ticker strings while preserving input order."""
    cleaned, issues = [], []
    for index, row in enumerate(rows):
        try:
            day = row["date"]
            if isinstance(day, str):
                parsed = date.fromisoformat(day)
                if parsed.isoformat() != day:
                    raise ValueError("Expected an ISO session date.")
                day = parsed
            if type(day) is not date:
                raise ValueError("Expected a date without a timestamp.")
            ticker = normalize_symbol(row["ticker"])
        except (KeyError, TypeError, ValueError):
            issues.append(_issue(row, "invalid_key", "error", "reject_batch", row_index=index))
            continue
        if row.keys() != set(MARKET_COLUMNS):
            issues.append(_issue(row, "invalid_columns", "error", "reject_batch", row_index=index))
            continue
        cleaned.append({**row, "date": day, "ticker": ticker})
    if issues:
        raise MarketQualityError(issues)
    return cleaned


def price_basis_by_ticker(tickers, source_manifests: Mapping[str, Mapping]) -> dict[str, str]:
    basis = {}
    for ticker in sorted(tickers):
        manifest = source_manifests.get(ticker, {})
        approved = (manifest.get("ticker") == ticker
                    and manifest.get("provider") == "polygon_massive"
                    and manifest.get("adjusted") is True)
        basis[ticker] = SPLIT_ADJUSTED if approved else UNAPPROVED
    return basis


def apply_price_basis(rows: Sequence[MarketRow], basis: Mapping[str, str]) -> list[MarketRow]:
    """Copy rows, aliasing close only for documented Polygon split-adjusted bars."""
    return [
        {**row, "adj_close": row["close"]} if basis[row["ticker"]] == SPLIT_ADJUSTED else dict(row)
        for row in rows
    ]


def previous_sessions(sessions: Sequence[date]) -> dict[date, date | None]:
    """Index a caller-supplied, complete and ordered exchange-session list."""
    if not sessions:
        raise ValueError("An explicit exchange-session list is required.")
    previous, result = None, {}
    for session in sessions:
        if type(session) is not date or (previous is not None and session <= previous):
            raise ValueError("Exchange sessions must be unique, ordered dates.")
        result[session] = previous
        previous = session
    return result


def validate_market_data(rows: Sequence[MarketRow], sessions: Mapping[date, date | None]) -> list[dict]:
    """Diagnose canonical rows without changing values or dropping observations."""
    issues, seen, first = [], set(), {}
    previous_key = None
    for row in rows:
        day, ticker = row["date"], row["ticker"]
        key = day, ticker
        if key in seen:
            issues.append(_issue(row, "duplicate_key", "error", "reject_batch"))
        seen.add(key)
        if previous_key is not None and key < previous_key:
            issues.append(_issue(row, "out_of_order", "warning", "sort_for_processing"))
        previous_key = key
        if day not in sessions:
            issues.append(_issue(row, "non_session_date", "error", "retain_exclude"))
        else:
            first[ticker] = min(day, first.get(ticker, day))
        valid_prices = {}
        for field in MARKET_COLUMNS[2:]:
            value = row[field]
            if value is None and field == "adj_close":
                continue  # Null is normal for acquisition and unapproved price bases.
            if value is None:
                issues.append(_issue(row, "missing_value", "error", "retain_exclude", field=field))
            elif type(value) not in (float, int):
                issues.append(_issue(row, "nonnumeric_value", "error", "reject_batch", field=field))
            elif not isfinite(value):
                issues.append(_issue(row, "nonfinite_value", "error", "retain_exclude", field=field))
            elif value < 0 or (field != "volume" and value == 0):
                issues.append(_issue(row, "invalid_sign", "error", "retain_exclude", field=field))
            elif field == "volume":
                if value == 0:
                    issues.append(_issue(row, "zero_volume", "warning", "retain", field=field))
            else:
                valid_prices[field] = value
        if all(field in valid_prices for field in ("open", "high", "low", "close")):
            if not (valid_prices["low"] <= min(valid_prices["open"], valid_prices["close"])
                    <= max(valid_prices["open"], valid_prices["close"]) <= valid_prices["high"]):
                issues.append(_issue(row, "ohlc_bounds", "error", "retain_exclude"))
    for row in rows:
        day, ticker = row["date"], row["ticker"]
        expected = sessions.get(day)
        first_session = first.get(ticker)
        # Report observed-history gaps without inferring listing dates.
        if (expected is not None and first_session is not None and first_session < day
                and (expected, ticker) not in seen):
            issues.append(_issue(row, "missing_previous_session", "warning",
                                 "leave_return_missing", previous_session=expected.isoformat()))
    return issues


def invalid_market_keys(issues) -> set[tuple[date, str]]:
    return {(date.fromisoformat(issue["date"]), issue["ticker"]) for issue in issues
            if issue["handling"] == "retain_exclude"}


def calculate_daily_returns(rows: Sequence[MarketRow], sessions: Mapping[date, date | None],
                            basis: Mapping[str, str], invalid_keys: set, *,
                            diagnostics: list[dict] | None = None) -> list[DailyReturnRow]:
    """Return rows dated at realization, using the exact preceding session."""
    prices = {(row["date"], row["ticker"]): row["adj_close"] for row in rows
              if basis[row["ticker"]] == SPLIT_ADJUSTED
              and (row["date"], row["ticker"]) not in invalid_keys}
    result = []
    for row in rows:
        day, ticker = row["date"], row["ticker"]
        previous = sessions.get(day)
        price, prior = prices.get((day, ticker)), prices.get((previous, ticker))
        value = price / prior - 1 if price is not None and prior is not None else None
        if value is not None and not isfinite(value):
            if diagnostics is not None:
                diagnostics.append(_issue(row, "nonfinite_return", "error", "leave_return_missing"))
            value = None
        result.append({"date": day, "ticker": ticker, "previous_session": previous,
                       "return_value": value})
    return result


def build_historical_eligibility(rows: Sequence[MarketRow], basis: Mapping[str, str],
                                 invalid_keys: set, config: ResearchConfig = CONFIG, *,
                                 sessions: Mapping[date, date | None],
                                 ) -> list[HistoricalEligibilityRow]:
    """Count valid exchange-session bars through each ordered observation."""
    history = defaultdict(int)
    result = []
    previous_key = None
    for row in rows:
        day, ticker = row["date"], row["ticker"]
        key = day, ticker
        if previous_key is not None and key <= previous_key:
            raise ValueError("Eligibility requires ordered, unique market keys.")
        previous_key = key
        reasons = []
        if day not in sessions or key in invalid_keys:
            reasons.append("invalid_observation")
        if basis[ticker] != SPLIT_ADJUSTED:
            reasons.append("unapproved_price_basis")
        if not reasons:
            history[ticker] += 1
            if row["adj_close"] < config.eligibility_min_price:
                reasons.append("below_min_price")
            if row["volume"] < config.eligibility_min_volume:
                reasons.append("below_min_volume")
        if history[ticker] < config.eligibility_min_observations:
            reasons.append("insufficient_history")
        result.append({"date": day, "ticker": ticker, "eligible": not reasons,
                       "valid_observations": history[ticker], "reasons": reasons})
    return result


def return_diagnostics(returns: Sequence[DailyReturnRow], threshold: float) -> list[dict]:
    issues = []
    for row in returns:
        value = row["return_value"]
        if value is not None and abs(value) >= threshold:
            issues.append(_issue(row, "large_daily_move", "warning", "retain", return_value=value))
    return issues
