"""Shared raw-factor boundary and future alpha research stage contracts."""
from datetime import date
from typing import Protocol, Sequence

from ..contracts import FactorMetricRow, FactorRow, ForwardTargetRow, PredictionRow, PreparedFactorRow, ReturnRow
from .inputs import FactorInputs
from .library.metadata import FactorSpec


class FactorCalculator(Protocol):
    """Return raw, unlagged values; preprocessing alone applies shared lag."""
    def calculate(
        self, inputs: FactorInputs, specs: Sequence[FactorSpec] | None = None, *,
        include_legacy: bool = False,
    ) -> Sequence[FactorRow]: ...


class FactorPreprocessor(Protocol):
    """Apply one-session lag once, availability masks and approved normalization."""
    def prepare(self, raw_factors: Sequence[FactorRow]) -> Sequence[PreparedFactorRow]: ...


class ForwardTargetBuilder(Protocol):
    def build(self, horizons: Sequence[int] | None = None) -> Sequence[ForwardTargetRow]: ...


class FactorResearch(Protocol):
    def evaluate(
        self, factors: Sequence[FactorRow], targets: Sequence[ReturnRow]
    ) -> Sequence[FactorMetricRow]: ...


class AlphaPredictor(Protocol):
    """Chronological internal Train/Validation followed by outer OOS prediction."""
    def predict_oos(
        self,
        factors: Sequence[FactorRow],
        targets: Sequence[ReturnRow],
        *,
        rebalance_dates: Sequence[date],
    ) -> Sequence[PredictionRow]: ...

