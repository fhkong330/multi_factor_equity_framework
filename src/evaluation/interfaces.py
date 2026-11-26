"""Shared evaluation boundary for the same realized holding-return calendar."""
from typing import Protocol, Sequence

from ..contracts import HoldingReturnRow, MetricRow


class StrategyEvaluator(Protocol):
    def compare(self, returns: Sequence[HoldingReturnRow]) -> Sequence[MetricRow]: ...

