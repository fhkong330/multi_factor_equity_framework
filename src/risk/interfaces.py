"""FF3 risk output contract; numeric arrays remain library-independent."""
from dataclasses import dataclass
from datetime import date
from typing import Protocol, Sequence

from ..contracts import FF3Row, MonthlyRiskReturnRow


@dataclass(frozen=True)
class FF3RiskSnapshot:
    as_of: date
    # Rows/columns must follow these exact asset/factor orders.
    tickers: tuple[str, ...]
    factor_names: tuple[str, ...]
    betas: tuple[tuple[float, ...], ...]
    factor_covariance: tuple[tuple[float, ...], ...]
    residual_variances: tuple[float, ...]
    return_unit: str  # monthly_decimal_return_squared for covariance components
    window_start: date | None = None
    window_end: date | None = None
    latest_factor_month: date | None = None
    assumed_available_on: date | None = None
    availability_verified: bool = False
    observation_counts: tuple[int, ...] = ()
    unavailable_tickers: tuple[tuple[str, str], ...] = ()
    provenance: tuple[tuple[str, str], ...] = ()


class FF3RiskEstimator(Protocol):
    """Monthly Sigma = B F B-transpose + diagonal residual variance."""
    def estimate(
        self, returns: Sequence[MonthlyRiskReturnRow], factors: Sequence[FF3Row], *, as_of: date
    ) -> FF3RiskSnapshot: ...

