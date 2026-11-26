"""Independent Portfolio settings. No Alpha/Risk configuration is mutated."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PortfolioConfig:
    alpha_policy: str = 'quality'
    alpha_model: str = 'ols'
    alpha_horizon_sessions: int = 20
    long_candidates: int = 30
    short_candidates: int = 30
    pca_components: int = 2
    kmeans_clusters: int = 5
    random_seed: int = 42
    kmeans_n_init: int = 10
    pca_solver: str = 'full'
    kmeans_init: str = 'k-means++'
    kmeans_algorithm: str = 'lloyd'
    # Future design metadata only; no weights/optimization are implemented here.
    future_long_exposure: float = 1.0
    future_short_exposure: float = -1.0
    future_gross_exposure: float = 2.0
    future_net_exposure: float = 0.0
    future_max_absolute_weight: float = .10
    future_solver: str = 'SLSQP'
    proposed_utility_risk_aversion: float = 4.0
    utility_risk_aversion_status: str = 'pending_Task7B'


PORTFOLIO_CONFIG = PortfolioConfig()
