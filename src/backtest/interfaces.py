"""Minimal legacy protocols; engine.run_backtest exposes richer session/state outputs.

The signed daily engine requires explicit exchange sessions, execution mode and
date bounds; see backtest.contracts.BacktestResult and backtest.engine.run_backtest.
These original Protocol signatures remain available without changing shared rows.
"""
from datetime import date
from typing import Protocol, Sequence

from ..contracts import HoldingReturnRow, MarketRow, WeightRow


class MonthlyRebalanceSchedule(Protocol):
    def dates(self, available_sessions: Sequence[date]) -> Sequence[date]: ...


class HoldingsBacktest(Protocol):
    def evaluate(
        self,
        weights: Sequence[WeightRow],
        market: Sequence[MarketRow],
        *,
        rebalance_dates: Sequence[date],
    ) -> Sequence[HoldingReturnRow]: ...

