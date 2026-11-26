"""Task7B settings, independent of frozen Alpha/Risk/candidate configuration."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WeightConfig:
    long_exposure: float = 1.0
    short_exposure: float = -1.0
    gross_exposure: float = 2.0
    net_exposure: float = 0.0
    max_absolute_weight: float = .10
    long_candidates: int = 30
    short_candidates: int = 30
    solver: str = 'SLSQP'
    risk_aversion: float = 4.0
    max_iterations: int = 2000
    solver_ftol: float = 1e-12
    exposure_tolerance: float = 1e-8
    bound_tolerance: float = 1e-9
    active_bound_tolerance: float = 1e-7
    nonzero_tolerance: float = 1e-8
    objective_tolerance: float = 1e-9
    kkt_tolerance: float = 1e-6
    initialization_sensitivity_tolerance: float = 1e-6


WEIGHT_CONFIG=WeightConfig()
STRATEGIES={
    'S1':('none','equal_weight'), 'S2':('none','max_sharpe'), 'S3':('none','mean_variance'),
    'S4':('pca_kmeans','equal_weight'), 'S5':('pca_kmeans','max_sharpe'), 'S6':('pca_kmeans','mean_variance'),
}
