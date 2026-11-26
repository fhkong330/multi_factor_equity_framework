"""Both strategy variants consume identical alpha and risk inputs."""
from datetime import date
from typing import Literal, Protocol, Sequence

from ..contracts import CandidateRow, PredictionRow, WeightRow
from ..risk.interfaces import FF3RiskSnapshot


class CandidateSelector(Protocol):
    def select(
        self,
        predictions: Sequence[PredictionRow],
        risk: FF3RiskSnapshot,
        *,
        as_of: date,
        diversification: Literal["none", "pca_kmeans"],
    ) -> Sequence[CandidateRow]: ...


class LongShortOptimizer(Protocol):
    """Signed weights; objective and net/gross/box policies are unresolved."""
    def optimize(
        self,
        predictions: Sequence[PredictionRow],
        candidates: Sequence[CandidateRow],
        risk: FF3RiskSnapshot,
        *,
        as_of: date,
        strategy_id: str,
    ) -> Sequence[WeightRow]: ...

