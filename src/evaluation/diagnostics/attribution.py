"""Reconstruct signed market P&L by side using saved marks/fills/events only."""
import numpy as np
import pandas as pd


def attribute(tables):
    state=tables['daily_state'];positions=tables['daily_positions'];fills=tables['fills'];actions=tables['corporate_actions']
    pby={d:g.set_index('ticker').to_dict('index') for d,g in positions.groupby('date')};fby={d:g.set_index('ticker').to_dict('index') for d,g in fills.groupby('execution_date')};aby={d:g.to_dict('records') for d,g in actions.groupby('date')}
    previous={};daily=[];docs=[];initial=float(state.nav.iloc[0]);previous_nav=initial
    for row in state.itertuples():
        old={t:dict(v) for t,v in previous.items()};current=pby.get(row.date,{});ownfills=fby.get(row.date,{})
        for action in aby.get(row.date,[]):
            if action['ticker'] in old:
                x=old[action['ticker']];before=x['quantity']*x['valuation_price'];x['quantity']*=action['exchange_ratio'];x['valuation_price']/=action['exchange_ratio']
                np.testing.assert_allclose(x['quantity']*x['valuation_price'],before,atol=1e-8,rtol=1e-12)
            if abs(action['cash_change'])+abs(action['commission'])+abs(action['slippage_cost'])+abs(action['executed_turnover'])>0:raise ValueError('Corporate conversion created cash/cost/turnover.')
        short_total=sum(-v['quantity']*v['valuation_price'] for v in old.values() if v['quantity']<0)
        long=0.;short=0.;doc=None
        for ticker in set(old)|set(current)|set(ownfills):
            prior=old.get(ticker);now=current.get(ticker);fill=ownfills.get(ticker)
            q0=0. if prior is None else float(prior['quantity']);q1=0. if now is None else float(now['quantity']);long_part=0.;short_part=0.
            if fill is not None:
                price=float(fill['reference_open']);delta=float(fill['signed_quantity'])
                np.testing.assert_allclose(q0+delta,q1,atol=1e-9,rtol=1e-10)
                overnight=0. if prior is None else q0*(price-float(prior['valuation_price']))
                intraday=0. if now is None else q1*(float(now['valuation_price'])-price)
                if q0>0:long_part+=overnight
                elif q0<0:short_part+=overnight
                if q1>0:long_part+=intraday
                elif q1<0:short_part+=intraday
            else:
                np.testing.assert_allclose(q0,q1,atol=1e-9,rtol=1e-10)
                change=0. if prior is None else q0*(float(now['valuation_price'])-float(prior['valuation_price']))
                if q0>0:long_part+=change
                elif q0<0:short_part+=change
            long+=long_part;short+=short_part
            if ticker=='DOC':
                borrow=float(row.borrow_cost)*(-q0*float(prior['valuation_price']))/short_total if q0<0 and short_total>0 else 0.
                commission=0. if fill is None else float(fill['commission']);slippage=0. if fill is None else float(fill['slippage_cost'])
                doc=dict(strategy_id=row.strategy_id,mode=row.mode,date=row.date,long_market_pnl=long_part,short_market_pnl=short_part,market_pnl=long_part+short_part,commission=commission,slippage=slippage,borrow_cost=borrow,direct_net_pnl=long_part+short_part-commission-slippage-borrow,borrow_allocation='prior-close short notional share of saved aggregate borrow')
        attributed=long+short-row.commission-row.slippage_cost-row.borrow_cost;residual=float(row.pnl-attributed)
        np.testing.assert_allclose(long+short,row.market_pnl,atol=1e-6,rtol=1e-10)
        np.testing.assert_allclose(attributed,row.pnl,atol=1e-6,rtol=1e-10)
        daily.append(dict(strategy_id=row.strategy_id,mode=row.mode,date=row.date,previous_nav=previous_nav,long_market_pnl=long,short_market_pnl=short,commission=row.commission,slippage=row.slippage_cost,borrow_cost=row.borrow_cost,attributed_pnl=attributed,actual_pnl=row.pnl,reconciliation_residual=residual,units='USD'))
        if doc is not None:docs.append(doc)
        previous=current;previous_nav=row.nav
    result=pd.DataFrame(daily)
    np.testing.assert_allclose(result.actual_pnl.sum(),state.nav.iloc[-1]-initial,atol=1e-6,rtol=1e-10)
    return result,pd.DataFrame(docs)
