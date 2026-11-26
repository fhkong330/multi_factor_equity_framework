"""Session-driven signed shares/cash. No labels, optimization or upstream imports."""
from dataclasses import asdict
from datetime import date
import math
import numpy as np
import pandas as pd
from .config import BACKTEST_CONFIG
from .contracts import BacktestResult,PortfolioState,PendingOrder,OUTPUT_COLUMNS


class BacktestError(ValueError):
    def __init__(self,message,**context):
        self.context=context;super().__init__(message+' '+str(context))


def positive_nav(value,day,phase):
    if not math.isfinite(value) or value<=0:raise BacktestError('Nonpositive/nonfinite NAV; simulation stopped.',date=str(day),phase=phase,nav=value)
    return value


class MarketBook:
    def __init__(self,market):
        frame=pd.DataFrame(market).copy()
        if not {'date','ticker','open','close'}.issubset(frame):raise BacktestError('Missing market fields.')
        frame['date']=pd.to_datetime(frame.date,errors='raise').dt.date
        if frame.duplicated(['date','ticker']).any():raise BacktestError('Duplicate market keys.')
        self.rows={(r.date,r.ticker):(r.open,r.close) for r in frame.itertuples()}

    def price(self,day,ticker,field):
        row=self.rows.get((day,ticker));value=None if row is None else row[0 if field=='open' else 1]
        # A future close/high/low never determines whether today's opening price is usable.
        try:return float(value) if math.isfinite(float(value)) and float(value)>0 else None
        except (TypeError,ValueError):return None


def signal_schedule(targets,sessions,start,end,data_end,strategy,mode):
    days=tuple(sessions)
    if not days or tuple(sorted(set(days)))!=days or any(type(d) is not date for d in days):raise BacktestError('Unique sorted exchange-session dates required.')
    own=targets.copy();own['date']=pd.to_datetime(own.date).dt.date
    rows=[];schedule={}
    for signal,group in own.groupby('date',sort=True):
        if signal not in days:raise BacktestError('Signal outside supplied exchange calendar.',signal=str(signal))
        future=next((day for day in days if day>signal),None)
        if future is None:raise BacktestError('Calendar must extend beyond final signal; do not guess next session.')
        if future>data_end:status='unexecuted_outside_market_data'
        elif future<start:status='before_run_no_holdings_assumed'
        elif future>end:status='after_bounded_run'
        else:status='scheduled';schedule[future]=group
        rows.append(dict(strategy_id=strategy,mode=mode,signal_date=signal,scheduled_execution=future,status=status))
    return rows,schedule


def run_backtest(targets,market,sessions,*,strategy_id,mode,start,end,data_end=None,config=BACKTEST_CONFIG):
    """Start in cash at start, execute only supplied targets; no warm-start inference."""
    commission_rate,slippage_rate,borrow_rate=config.costs(mode)
    if type(start) is not date or type(end) is not date or start>end:raise BacktestError('Explicit ordered start/end required.')
    target=pd.DataFrame(targets).copy()
    if not {'date','ticker','weight','strategy_id'}.issubset(target) or target.empty:raise BacktestError('Explicit saved target rows required.')
    if not target.strategy_id.eq(strategy_id).all() or strategy_id not in ('S1','S2','S3','S4','S5','S6'):raise BacktestError('Exact strategy identifier required.')
    target['date']=pd.to_datetime(target.date).dt.date
    if target.duplicated(['date','ticker']).any() or not np.isfinite(target.weight.to_numpy(dtype=float)).all():raise BacktestError('Duplicate/nonfinite target keys/weights.')
    for signal,group in target.groupby('date'):
        weights=group.weight.to_numpy(dtype=float)
        if not np.isclose(weights[weights>0].sum(),1.,atol=1e-8,rtol=0) or not np.isclose(weights[weights<0].sum(),-1.,atol=1e-8,rtol=0):raise BacktestError('Target side budgets differ from +1/-1.')
        for field,inclusive in [('alpha_available_on',True),('risk_assumed_available_on',False),('feature_observed_through',False)]:
            if field in group:
                observed=pd.to_datetime(group[field],errors='raise').dt.date
                if observed.isna().any() or not (observed.le(signal) if inclusive else observed.lt(signal)).all():raise BacktestError('Target information cutoff violation.',field=field,signal=str(signal))
    book=market if isinstance(market,MarketBook) else MarketBook(market)
    if data_end is None:data_end=max(d for d,_ in book.rows)
    if end>data_end:raise BacktestError('Run end outside observed dataset boundary.')
    records={name:[] for name in OUTPUT_COLUMNS};state=PortfolioState(cash=config.initial_nav,nav=config.initial_nav)
    records['signal_schedule'],scheduled=signal_schedule(target,sessions,start,end,data_end,strategy_id,mode)
    active_days=[d for d in sessions if start<=d<=end]
    if not active_days:raise BacktestError('No exchange sessions in run.')
    session_index={day:i for i,day in enumerate(sessions)}
    base=dict(strategy_id=strategy_id,mode=mode)
    def missing(day,ticker,field,event,signal=None):
        records['missing_price_events'].append(dict(**base,date=day,signal_date=signal or state.active_signal,ticker=ticker,field=field,event=event))
    def event(order,day,kind,**extra):
        records['pending_events'].append(dict(**base,signal_date=order.signal_date,execution_date=day,ticker=order.ticker,order_id=order.order_id,event=kind,**extra))
    def mark_open(day):
        values={}
        for ticker,q in state.quantities.items():
            price=book.price(day,ticker,'open')
            if price is not None:state.last_prices[ticker]=(price,day,'open')
            elif ticker not in state.last_prices:raise BacktestError('Existing position has no known valuation.',ticker=ticker,date=str(day))
            else:missing(day,ticker,'open','pretrade_valuation_last_known_not_executable')
            values[ticker]=q*state.last_prices[ticker][0]
        return values
    for day in active_days:
        previous_nav=state.nav;old_quantities=dict(state.quantities);old_prices={t:state.last_prices[t][0] for t in old_quantities}
        elapsed=0 if state.previous_date is None else (day-state.previous_date).days
        borrow=state.previous_short_notional*borrow_rate*elapsed/365.
        state.cash-=borrow;state.borrow_cost+=borrow
        records['borrow_costs'].append(dict(**base,date=day,signal_date=state.active_signal,previous_date=state.previous_date,
            calendar_days=elapsed,short_notional_basis=state.previous_short_notional,annual_rate=borrow_rate,borrow_cost=borrow))
        positive_nav(previous_nav-borrow,day,'borrow_accrual')
        opens=mark_open(day);pre_nav=positive_nav(state.cash+sum(opens.values()),day,'pretrade_open')
        if day in scheduled:
            group=scheduled[day];signal=group.date.iloc[0]
            if not signal<day:raise BacktestError('Signal cannot execute same session.')
            for order in state.pending.values():event(order,day,'superseded_by_new_target',new_signal_date=signal)
            state.pending.clear();state.active_signal=signal
            weights=dict(zip(group.ticker,group.weight))
            for ticker in sorted(set(weights)|set(state.quantities)):
                w=float(weights.get(ticker,0.));q=state.quantities.get(ticker,0.);price=book.price(day,ticker,'open')
                notional=w*pre_nav;desired=notional/price if price is not None else 0. if w==0 else None
                delta=None if desired is None else desired-q
                identity=f'{strategy_id}:{mode}:{signal}:{ticker}'
                order=PendingOrder(identity,ticker,signal,day,w,notional,pre_nav,-q if w==0 else None)
                records['target_positions'].append(dict(**base,signal_date=signal,execution_date=day,ticker=ticker,target_weight=w,
                    target_notional=notional,desired_quantity=desired,reference_open=price,sizing_nav=pre_nav,existing_quantity=q))
                no_change=delta==0
                records['requested_orders'].append(dict(**base,signal_date=signal,execution_date=day,ticker=ticker,order_id=identity,
                    requested_quantity=delta,target_notional=notional,reference_open=price,sizing_nav=pre_nav,
                    status='no_change' if no_change else 'pending_price' if price is None else 'ready',
                    closure_quantity=order.closure_quantity,sizing_policy=config.deferred_sizing))
                if not no_change:state.pending[ticker]=order;event(order,day,'created')
        day_fills=[];commissions=0.;slippage=0.;turnover=0.
        for ticker,order in list(state.pending.items()):
            price=book.price(day,ticker,'open')
            if price is None:
                missing(day,ticker,'open','deferred_order_no_fill',order.signal_date);event(order,day,'deferred_missing_open');continue
            q=state.quantities.get(ticker,0.)
            delta=order.closure_quantity if order.closure_quantity is not None else order.target_notional/price-q
            if delta==0:event(order,day,'completed_no_trade');del state.pending[ticker];continue
            fill_price=price*(1+slippage_rate if delta>0 else 1-slippage_rate)
            notional=abs(delta)*fill_price;fee=notional*commission_rate;slip=abs(delta)*(abs(fill_price-price))
            cash_change=-delta*fill_price-fee;state.cash+=cash_change
            new_q=q+delta
            if new_q==0:state.quantities.pop(ticker,None)
            else:state.quantities[ticker]=new_q
            state.last_prices[ticker]=(price,day,'open')
            fill=dict(**base,signal_date=order.signal_date,execution_date=day,ticker=ticker,order_id=order.order_id,
                signed_quantity=delta,reference_open=price,execution_price=fill_price,executed_notional=notional,
                commission=fee,slippage_cost=slip,cash_change=cash_change,pre_trade_nav=pre_nav,
                executed_turnover=notional/pre_nav,scheduled_execution=order.scheduled_execution,deferred=day>order.scheduled_execution,
                requested_target_notional=order.target_notional,sizing_nav=order.sizing_nav)
            records['fills'].append(fill);day_fills.append(fill);commissions+=fee;slippage+=slip;turnover+=notional/pre_nav
            state.commission+=fee;state.slippage+=slip;event(order,day,'filled');del state.pending[ticker]
        if day in scheduled or day_fills:
            values={t:q*state.last_prices[t][0] for t,q in state.quantities.items()}
            post=positive_nav(state.cash+sum(values.values()),day,'posttrade_open')
            latest=target[target.date.eq(state.active_signal)];desired=dict(zip(latest.ticker,latest.weight))
            deviation=sum(abs(values.get(t,0.)/post-desired.get(t,0.)) for t in set(values)|set(desired))
            records['execution_diagnostics'].append(dict(**base,date=day,signal_date=state.active_signal,execution_date=day,
                pre_trade_nav=pre_nav,post_trade_open_nav=post,actual_open_gross=sum(abs(v) for v in values.values())/post,
                actual_open_net=sum(values.values())/post,target_weight_l1_deviation=deviation,pending_orders=len(state.pending),
                original_target_gross=2.,original_target_net=0.,commission=commissions,slippage_cost=slippage))
        position_rows=[];values={};stale_count=0
        for ticker,q in sorted(state.quantities.items()):
            close=book.price(day,ticker,'close');stale=close is None
            if close is not None:state.last_prices[ticker]=(close,day,'close')
            elif ticker not in state.last_prices:raise BacktestError('Position cannot be valued.',ticker=ticker,date=str(day))
            else:missing(day,ticker,'close','stale_valuation_only')
            price,observed,field=state.last_prices[ticker];value=q*price;values[ticker]=value;stale_count+=stale
            position_rows.append(dict(**base,date=day,signal_date=state.active_signal,ticker=ticker,quantity=q,valuation_price=price,
                price_observed_on=observed,price_field=field,stale=stale,stale_sessions=session_index[day]-session_index[observed],
                stale_calendar_days=(day-observed).days,market_value=value,actual_weight=None))
        nav=positive_nav(state.cash+sum(values.values()),day,'daily_close')
        for row in position_rows:row['actual_weight']=row['market_value']/nav
        records['daily_positions'].extend(position_rows)
        # Independent marked-price P&L identity, with slippage already in cash fills.
        market_pnl=sum(q*(state.last_prices[t][0]-old_prices[t]) for t,q in old_quantities.items())
        market_pnl+=sum(f['signed_quantity']*(state.last_prices[f['ticker']][0]-f['reference_open']) for f in day_fills)
        expected=previous_nav+market_pnl-commissions-slippage-borrow;error=nav-expected
        if not np.isclose(nav,expected,atol=config.reconciliation_atol,rtol=config.reconciliation_rtol):raise BacktestError('Daily P&L/cash reconciliation failed.',date=str(day),error=error)
        long=sum(v for v in values.values() if v>0);short=sum(v for v in values.values() if v<0)
        records['daily_state'].append(dict(**base,date=day,signal_date=state.active_signal,execution_date=day if day_fills else None,
            cash=state.cash,long_market_value=long,short_market_value=short,nav=nav,pnl=nav-previous_nav,daily_return=nav/previous_nav-1,
            gross_exposure=(long-short)/nav,net_exposure=(long+short)/nav,stale_count=stale_count,pending_orders=len(state.pending),
            commission=commissions,slippage_cost=slippage,borrow_cost=borrow,executed_turnover=turnover,market_pnl=market_pnl,reconciliation_error=error,
            cumulative_commission=state.commission,cumulative_slippage=state.slippage,cumulative_borrow=state.borrow_cost,
            fills=len(day_fills),positions=len(state.quantities),nav_cash_position_error=nav-state.cash-sum(values.values())))
        state.nav=nav;state.previous_date=day;state.previous_short_notional=-short
    tables={}
    for name,rows in records.items():
        frame=pd.DataFrame(rows)
        for column in OUTPUT_COLUMNS[name]:
            if column not in frame:frame[column]=pd.Series(dtype='object')
        tables[name]=frame
    if not tables['fills'].empty and tables['fills'].order_id.duplicated().any():raise BacktestError('Duplicate fill detected.')
    return BacktestResult(tables,state,dict(strategy_id=strategy_id,mode=mode,start=start,end=end,data_end=data_end,
        configuration=asdict(config),initial_cash=config.initial_nav,financing='simplified short proceeds in cash; not withdrawable cash or broker margin',
        borrowed_interval='prior-close short mark times elapsed calendar dates / 365; accrued before current open, no post-fill charge in that session',
        turnover='sum absolute executed notional / same-session pre-trade marked-open NAV after overnight borrow',
        terminal_liquidation=False,dividends=False))
