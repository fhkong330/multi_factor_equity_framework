"""Independent Evaluation conventions; frozen upstream configuration is unchanged."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationConfig:
    sessions_per_year: int = 252
    ddof: int = 1
    rf_policy: str = 'realized_monthly_geometric_full_XNYS_month_ex_post_only'
    turnover_policy: str = 'actual_fill_notional_over_pretrade_NAV_no_half'
    denominator_atol: float = 1e-15


EVALUATION_CONFIG = EvaluationConfig()
ROOT = Path('artifacts/evaluation/performance/quality_ols_20d')
