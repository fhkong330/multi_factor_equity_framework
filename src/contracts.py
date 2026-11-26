"""Dependency-free row contracts; these describe schemas, not validation."""
from datetime import date
from typing import Literal, TypedDict

MARKET_COLUMNS = (
    "date", "ticker", "open", "high", "low", "close", "adj_close", "volume"
)
MARKET_KEY = ("date", "ticker")
FACTOR_KEY = ("date", "ticker", "factor_id")
PREDICTION_KEY = ("date", "ticker", "model_id", "model_version", "target_id")
WEIGHT_KEY = ("date", "ticker", "strategy_id")


class MarketRow(TypedDict):
    date: date
    ticker: str
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    adj_close: float | None
    volume: float | None


class EligibilityRow(TypedDict):
    date: date
    ticker: str
    eligible: bool


class HistoricalEligibilityRow(EligibilityRow):
    valid_observations: int
    reasons: list[str]


class DailyReturnRow(TypedDict):
    date: date
    ticker: str
    previous_session: date | None
    return_value: float | None


class ReturnRow(TypedDict):
    date: date
    ticker: str
    end_date: date | None
    return_value: float | None
    target_id: str


class ForwardTargetRow(ReturnRow):
    horizon_sessions: int
    available_on: date | None
    interior_missing_sessions: int | None


class MonthlyRiskReturnRow(TypedDict):
    """Realized calendar-month price return; never a forward Alpha target."""
    date: date
    ticker: str
    previous_endpoint: date
    current_endpoint: date
    previous_close: float | None
    current_close: float | None
    return_value: float | None
    quality_reason: str
    interior_missing_sessions: int
    price_basis: str


class FactorRow(TypedDict):
    date: date
    ticker: str
    factor_id: str
    value: float | None
    observed_through: date | None
    available_on: date | None


class PreparedFactorRow(FactorRow):
    source_date: date | None
    source_available_on: date | None


class PredictionRow(TypedDict):
    date: date
    ticker: str
    model_id: str
    model_version: str
    target_id: str
    prediction: float | None
    train_label_end: date | None
    validation_label_end: date | None
    available_on: date | None


class WeightRow(TypedDict):
    date: date
    ticker: str
    strategy_id: str
    weight: float


class CandidateRow(TypedDict):
    date: date
    ticker: str
    side: Literal["long", "short"]


class HoldingReturnRow(TypedDict):
    date: date
    end_date: date
    strategy_id: str
    return_value: float | None


class MetricRow(TypedDict):
    strategy_id: str
    metric: str
    value: float | None


class FactorMetricRow(TypedDict):
    factor_id: str
    target_id: str
    metric: str
    value: float | None


class FF3Row(TypedDict):
    date: date
    available_on: date | None
    mkt_rf: float | None
    smb: float | None
    hml: float | None
    rf: float | None

