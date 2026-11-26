"""Independent Task8A assumptions; never alter frozen upstream settings."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BacktestConfig:
    initial_nav: float = 1_000_000.
    commission_rate: float = .0001
    slippage_rate: float = .0004
    annual_borrow_rate: float = .01
    cash_interest_rate: float = 0.
    additional_financing_rate: float = 0.
    long_exposure: float = 1.
    short_exposure: float = -1.
    execution_policy: str = 'next_exchange_session_open'
    valuation_policy: str = 'daily_close_last_valid_valuation_only'
    borrow_policy: str = 'previous_close_short_notional_ACT365_elapsed_calendar_days'
    deferred_sizing: str = 'frozen_rebalance_target_notional_divided_by_first_valid_open'
    fractional_shares: bool = True
    terminal_liquidation: bool = False
    reconciliation_atol: float = 1e-6
    reconciliation_rtol: float = 1e-10

    def validate(self):
        numbers=[self.initial_nav,self.commission_rate,self.slippage_rate,self.annual_borrow_rate,
            self.cash_interest_rate,self.additional_financing_rate,self.reconciliation_atol,self.reconciliation_rtol]
        if not all(math.isfinite(v) and v>=0 for v in numbers) or self.initial_nav<=0 or self.slippage_rate>=1:
            raise ValueError('Finite nonnegative costs/tolerances, positive NAV and slippage<1 required.')
        if self.cash_interest_rate or self.additional_financing_rate or self.terminal_liquidation or not self.fractional_shares:
            raise ValueError('Only approved zero-interest/financing, fractional, no-liquidation policies implemented.')
        if (self.execution_policy!='next_exchange_session_open' or self.valuation_policy!='daily_close_last_valid_valuation_only'
            or self.borrow_policy!='previous_close_short_notional_ACT365_elapsed_calendar_days'
            or self.deferred_sizing!='frozen_rebalance_target_notional_divided_by_first_valid_open'):
            raise ValueError('Unsupported execution/valuation/borrow/deferred policy.')
        if self.long_exposure!=1. or self.short_exposure!=-1.:raise ValueError('Approved target budgets remain +1/-1.')

    def costs(self,mode):
        self.validate()
        if mode not in ('gross','net'):raise ValueError('Use explicit gross/net mode.')
        return (0.,0.,0.) if mode=='gross' else (self.commission_rate,self.slippage_rate,self.annual_borrow_rate)


BACKTEST_CONFIG=BacktestConfig()
SMOKE_WINDOWS={
    'initial_formation':('2023-02-28','2023-04-07'),
    'doc_deferred_closure':('2024-01-31','2024-03-08'),
}
