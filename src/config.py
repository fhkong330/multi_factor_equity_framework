"""Shared settings; no credentials are read until explicitly requested."""
import os
from dataclasses import dataclass

#@装饰器decorator，给下面的class增加功能。dataclass会自动帮助生成__init__(),不用手动编写初始化代码
@dataclass(frozen=True)
class ResearchConfig:
    data_provider: str = "polygon_massive"
    api_key_env: str = "POLYGON_API_KEY"
    prefer_local_cache: bool = True
    allow_network: bool = False
    universe_source: str = "https://en.wikipedia.org/wiki/List_of_S&P_500_companies"
    historical_start: str = "2022-01-03"
    historical_end: str = "2024-12-31"
    provider_base_url: str = "https://api.polygon.io"
    provider_adjusted: bool = True
    request_timeout: float = 30.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 120.0
    request_spacing_seconds: float = 0.25
    max_pages: int = 1000
    feature_lag_sessions: int = 1
    factor_winsor_lower: float = 0.01
    factor_winsor_upper: float = 0.99
    factor_zscore_ddof: int = 1
    factor_min_cross_section: int = 3
    forward_return_horizons: tuple[int, ...] = (5, 10, 20)
    target_interior_policy: str = "endpoints_only"
    ic_min_cross_section: int = 8
    ic_rolling_sessions: int = 60
    ic_rolling_min_dates: int = 20
    factor_quantiles: int = 10
    selection_min_ic_dates: int = 100
    selection_min_factor_coverage: float = 0.50
    selection_min_ic_coverage: float = 0.50
    selection_min_abs_mean_ic: float = 0.0
    selection_min_abs_icir: float = 0.0
    selection_top_n: int = 5
    factor_redundancy_threshold: float = 0.90
    fs_policies: tuple[str, ...] = ("quality", "top5", "top10", "correlation", "ablation")
    fs_models: tuple[str, ...] = ("equal_weight", "ols", "ridge", "random_forest", "xgboost")
    fs_top_k: int = 10
    fs_quality_min_dates: int = 100
    fs_min_correlation_dates: int = 100
    fs_ablation_min_remaining: int = 5
    fs_ablation_min_validation_dates: int = 20
    fs_ablation_improvement: float = 0.005
    fs_rf_budget_seconds: float = 5400.0
    ml_training_sessions: int = 252
    ml_purge_sessions: int = 20
    ml_validation_sessions: int = 50
    ml_min_train_rows: int = 500
    ml_min_feature_fraction: float = 0.60
    ml_seed: int = 42
    ml_jobs: int = 2
    ml_ridge_alpha: float = 1.0
    ml_lasso_alpha: float = 0.001
    ml_elasticnet_alpha: float = 0.001
    ml_elasticnet_l1_ratio: float = 0.5
    ml_max_iter: int = 10000
    ml_rf_trees: int = 200
    ml_rf_depth: int = 5
    ml_rf_min_leaf: int = 5
    ml_xgb_trees: int = 300
    ml_xgb_learning_rate: float = 0.05
    ml_xgb_depth: int = 4
    ml_xgb_subsample: float = 0.8
    ml_xgb_colsample: float = 0.8
    ml_redundancy_policy: str = "training_exact_equal_alpha3_alpha6"
    ml_prediction_policy: str = "month_last_session_before_close"
    rebalance_frequency: str = "monthly"
    exchange_calendar: str = "XNYS"
    eligibility_min_observations: int = 20
    eligibility_min_price: float = 5.0
    eligibility_min_volume: float = 0.0
    suspicious_daily_return: float = 0.50
    # Unresolved research policies deliberately have no operational defaults.
    target_horizon: str | None = None
    validation_policy: str | None = None
    alpha_rank_policy: str | None = None
    ff3_lookback_months: int | None = None
    optimizer_objective: str | None = None
    exposure_policy: str | None = None
    candidate_policy: str | None = None
    evaluation_policy: str | None = None


CONFIG = ResearchConfig()


@dataclass(frozen=True)
class RiskDataConfig:
    """Risk-owned settings; never included in Alpha configuration fingerprints."""
    acquisition_start: str = "2019-12-01"
    acquisition_end: str = "2021-12-31"
    return_start: str = "2020-01"
    return_end: str = "2024-12"
    lookback_months: int = 36
    minimum_observations: int = 24
    ff3_complete_intervening_months: int = 1
    monthly_validity: str = "exact_endpoints_interior_flagged"
    request_spacing_seconds: float = 0.25


RISK_CONFIG = RiskDataConfig()


@dataclass(frozen=True)
class RiskEstimationConfig:
    """Numerical tolerances only; periods/availability stay in RISK_CONFIG."""
    minimum_factor_observations: int = 36
    covariance_ddof: int = 1
    symmetry_atol: float = 1e-12
    symmetry_rtol: float = 1e-10
    psd_atol: float = 1e-12
    psd_rtol: float = 1e-10


RISK_ESTIMATION_CONFIG = RiskEstimationConfig()


def get_polygon_api_key(config: ResearchConfig = CONFIG) -> str | None:
    """Lazy secret lookup: process environment wins; never logs values.

    Called only for an explicitly enabled, uncached provider request. Importing
    config, reading caches and offline tests never load the user's .env file.
    """
    if config.api_key_env in os.environ:
        return os.environ[config.api_key_env] or None
    from dotenv import load_dotenv
    from .paths import PROJECT_ROOT

    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False, interpolate=False)
    return os.environ.get(config.api_key_env) or None

