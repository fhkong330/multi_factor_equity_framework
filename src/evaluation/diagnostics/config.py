from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DiagnosticConfig:
    forecast_sessions: int = 20
    monthly_equivalent_sessions: float = 21.0  # 252/12, not actual calendar months
    ddof: int = 1
    sharpe_relative_floor: float = .05
    denominator_atol: float = 1e-15


CONFIG = DiagnosticConfig()
ROOT = Path('artifacts/evaluation/diagnostics/quality_ols_20d')
