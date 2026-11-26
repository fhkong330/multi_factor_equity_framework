"""Integration-owned paths only. Importing this module creates nothing."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
CACHE_DIR = PROJECT_ROOT / "cache"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RAW_DATA_DIR = DATASETS_DIR / "raw"
REFERENCE_DATA_DIR = DATASETS_DIR / "reference"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
DATA_BUNDLE_REPORT = Path("artifacts/reports/data_bundle.json")

# Project-relative paths for the guarded reference-data store.
FF3_SOURCE = Path("datasets/reference/F-F_Research_Data_Factors.csv")
FF3_PARQUET = Path("datasets/processed/ff3_monthly.parquet")
FF3_REPORT = Path("artifacts/reports/ff3_quality.json")
PROCESSED_MARKET = Path("datasets/processed/market")
MARKET_QUALITY_REPORT = Path("artifacts/reports/market_quality.json")
ALPHA_LIBRARY_ARTIFACTS = Path("artifacts/alpha/library")
PRODUCTION_FACTOR_ARTIFACTS = Path("artifacts/alpha/production")
PREPARED_FACTOR_ARTIFACTS = Path("artifacts/alpha/prepared")
FACTOR_EVALUATION_ARTIFACTS = Path("artifacts/alpha/evaluation")
ALPHA_MODEL_ARTIFACTS = Path("artifacts/alpha/models")
FEATURE_SELECTION_ARTIFACTS = Path("artifacts/alpha/feature_selection")
FINAL_ALPHA_ARTIFACTS = Path("artifacts/alpha/final")

# Risk-only acquisition and processing; existing Alpha/Data paths are unchanged.
RISK_RAW_DATA = Path("datasets/risk/raw")
RISK_PROCESSED_DATA = Path("datasets/risk/processed")
RISK_PREPARATION_REPORTS = Path("artifacts/risk/preparation")
RISK_ESTIMATION_ARTIFACTS = Path("artifacts/risk/estimation")
FINAL_RISK_ARTIFACTS = Path("artifacts/risk/final")
PORTFOLIO_SELECTION_ARTIFACTS = Path("artifacts/portfolio/selection")
PORTFOLIO_OPTIMIZATION_ARTIFACTS = Path("artifacts/portfolio/optimization")
FINAL_PORTFOLIO_ARTIFACTS = Path("artifacts/portfolio/final/quality_ols_20d")
BACKTEST_ENGINE_ARTIFACTS = Path("artifacts/backtest/engine")
BACKTEST_PRODUCTION_ARTIFACTS = Path("artifacts/backtest/production/quality_ols_20d")


def owned_output_path(relative_path: str | Path) -> Path:
    """Resolve an output within this project without creating it.

    Reject absolute paths, traversal and existing symlinks resolving outside root.
    Future writers must use this guard immediately before writing; this is not
    protection against concurrent filesystem changes.
    """
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise ValueError("Output must be relative to the integration project.")
    resolved = (PROJECT_ROOT / candidate).resolve()
    if resolved == PROJECT_ROOT or not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError("Output must be a file or directory inside this project.")
    return resolved

