"""Persisted execution tables and independent signed-accounting state."""
from dataclasses import dataclass,field
from datetime import date
from typing import TypedDict
import pandas as pd


class FillRow(TypedDict):
    strategy_id: str
    mode: str
    signal_date: date
    execution_date: date
    ticker: str
    order_id: str
    signed_quantity: float
    reference_open: float
    execution_price: float
    executed_notional: float
    commission: float
    slippage_cost: float
    cash_change: float
    pre_trade_nav: float
    executed_turnover: float


@dataclass
class PendingOrder:
    order_id: str
    ticker: str
    signal_date: date
    scheduled_execution: date
    target_weight: float
    target_notional: float
    sizing_nav: float
    closure_quantity: float | None


@dataclass
class PortfolioState:
    cash: float
    quantities: dict[str,float] = field(default_factory=dict)
    # market reference price, observation date and field; never an executable fallback.
    last_prices: dict[str,tuple[float,date,str]] = field(default_factory=dict)
    pending: dict[str,PendingOrder] = field(default_factory=dict)
    commission: float = 0.
    slippage: float = 0.
    borrow_cost: float = 0.
    nav: float = 0.
    previous_date: date | None = None
    previous_short_notional: float = 0.
    active_signal: date | None = None


@dataclass
class BacktestResult:
    tables: dict[str,pd.DataFrame]
    state: PortfolioState
    metadata: dict


# Minimum stable output schemas; richer diagnostic fields accompany these keys.
OUTPUT_COLUMNS={
    'signal_schedule':('strategy_id','mode','signal_date','scheduled_execution','status'),
    'target_positions':('strategy_id','mode','signal_date','execution_date','ticker','target_weight','target_notional','desired_quantity'),
    'requested_orders':('strategy_id','mode','signal_date','execution_date','ticker','order_id','requested_quantity','status'),
    'fills':tuple(FillRow.__annotations__),
    'pending_events':('strategy_id','mode','signal_date','execution_date','ticker','order_id','event'),
    'daily_positions':('strategy_id','mode','date','signal_date','ticker','quantity','valuation_price','price_observed_on','price_field','stale','stale_sessions','stale_calendar_days','market_value','actual_weight'),
    'daily_state':('strategy_id','mode','date','signal_date','execution_date','cash','long_market_value','short_market_value','nav','pnl','daily_return','gross_exposure','net_exposure','stale_count','pending_orders','commission','slippage_cost','borrow_cost','executed_turnover','market_pnl','reconciliation_error'),
    'missing_price_events':('strategy_id','mode','date','signal_date','ticker','field','event'),
    'borrow_costs':('strategy_id','mode','date','signal_date','previous_date','calendar_days','short_notional_basis','annual_rate','borrow_cost'),
    'execution_diagnostics':('strategy_id','mode','date','signal_date','execution_date','pre_trade_nav','post_trade_open_nav','actual_open_gross','actual_open_net','target_weight_l1_deviation','pending_orders'),
}
