# Public synthetic subset: numerical assertions retained; private orchestration tests are not distributed.
"""Causal synthetic accounting/execution tests; no production research or network."""
from dataclasses import replace
from datetime import date as D
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.backtest.engine import run_backtest, MarketBook, BacktestError
from src.backtest.config import BACKTEST_CONFIG
from src.backtest.contracts import OUTPUT_COLUMNS

class EngineTests(unittest.TestCase):

    def setUp(self):
        self.days = tuple((D.fromisoformat(s) for s in ['2024-01-31', '2024-02-01', '2024-02-02', '2024-02-05', '2024-02-06', '2024-02-07']))
        self.cfg = replace(BACKTEST_CONFIG, initial_nav=1000.0)

    def targets(self, entries=None):
        entries = entries or [(self.days[0], {'A': 1.0, 'B': -1.0})]
        return pd.DataFrame([dict(strategy_id='S5', date=d, ticker=t, weight=w) for d, weights in entries for t, w in weights.items()])

    def market(self):
        return pd.DataFrame([dict(date=d, ticker=t, open=10.0, close=10.0) for d in self.days for t in ('A', 'B', 'C')])

    def run_engine(self, targets=None, market=None, mode='gross', end=None, config=None):
        return run_backtest(self.targets() if targets is None else targets, self.market() if market is None else market, self.days, strategy_id='S5', mode=mode, start=self.days[0], end=end or self.days[-1], config=config or self.cfg)

    def test_next_session_initial_signed_cash_and_nav(self):
        result = self.run_engine()
        fills = result.tables['fills']
        daily = result.tables['daily_state']
        self.assertEqual(set(fills.execution_date), {self.days[1]})
        self.assertEqual(len(fills), 2)
        self.assertEqual(result.state.quantities, {'A': 100.0, 'B': -100.0})
        self.assertEqual(result.state.cash, 1000.0)
        np.testing.assert_allclose(daily.nav, 1000.0)
        self.assertEqual(daily.iloc[1].gross_exposure, 2.0)
        self.assertEqual(daily.iloc[1].net_exposure, 0.0)
        self.assertEqual(daily.iloc[0].positions, 0)
        self.assertEqual(daily.iloc[0].fills, 0)

    def test_long_gain_short_loss_and_natural_drift_no_daily_trades(self):
        market = self.market()
        market.loc[market.date.ge(self.days[2]) & market.ticker.eq('A'), ['open', 'close']] = 12.0
        market.loc[market.date.ge(self.days[2]) & market.ticker.eq('B'), ['open', 'close']] = 11.0
        result = self.run_engine(market=market)
        day = result.tables['daily_state'].iloc[2]
        self.assertAlmostEqual(day.nav, 1100.0)
        self.assertAlmostEqual(day.pnl, 100.0)
        self.assertAlmostEqual(day.daily_return, 0.1)
        self.assertAlmostEqual(day.gross_exposure, 2300 / 1100)
        self.assertAlmostEqual(day.net_exposure, 100 / 1100)
        self.assertEqual(len(result.tables['fills']), 2)
        self.assertEqual(result.state.quantities['A'], 100.0)

    def test_short_sale_cover_and_closure_signed_cash(self):
        targets = self.targets([(self.days[0], {'A': 1.0, 'B': -1.0}), (self.days[2], {'A': 1.0, 'C': -1.0})])
        result = self.run_engine(targets)
        fills = result.tables['fills']
        cover = fills[(fills.execution_date == self.days[3]) & fills.ticker.eq('B')].iloc[0]
        self.assertEqual(cover.signed_quantity, 100.0)
        self.assertEqual(cover.cash_change, -1000.0)
        self.assertNotIn('B', result.state.quantities)
        self.assertEqual(result.state.quantities['C'], -100.0)

    def test_position_reversals(self):
        targets = self.targets([(self.days[0], {'A': 1.0, 'B': -1.0}), (self.days[2], {'A': -1.0, 'B': 1.0})])
        result = self.run_engine(targets)
        later = result.tables['fills'][result.tables['fills'].execution_date.eq(self.days[3])]
        self.assertEqual(set(later.signed_quantity), {-200.0, 200.0})
        self.assertEqual(result.state.quantities, {'A': -100.0, 'B': 100.0})
        self.assertAlmostEqual(result.state.nav, 1000.0)

    def test_adverse_slippage_commission_no_double_deduction(self):
        cfg = replace(self.cfg, annual_borrow_rate=0.0)
        result = self.run_engine(mode='net', end=self.days[1], config=cfg)
        fills = result.tables['fills'].set_index('ticker')
        self.assertAlmostEqual(fills.loc['A', 'execution_price'], 10.004)
        self.assertAlmostEqual(fills.loc['B', 'execution_price'], 9.996)
        self.assertAlmostEqual(fills.commission.sum(), 0.2)
        self.assertAlmostEqual(fills.slippage_cost.sum(), 0.8)
        self.assertAlmostEqual(result.state.nav, 999.0)
        self.assertAlmostEqual(result.state.cash, 999.0)
        self.assertAlmostEqual(result.tables['daily_state'].iloc[-1].executed_turnover, 2.0)

    def test_weekend_borrow_no_preopening_or_after_closure_charge(self):
        targets = self.targets([(self.days[0], {'A': 1.0, 'B': -1.0}), (self.days[2], {'A': 1.0, 'C': -1.0})])
        result = self.run_engine(targets, mode='net', config=replace(self.cfg, commission_rate=0.0, slippage_rate=0.0))
        borrow = result.tables['borrow_costs'].set_index('date')
        self.assertEqual(borrow.loc[self.days[1], 'borrow_cost'], 0.0)
        self.assertAlmostEqual(borrow.loc[self.days[2], 'borrow_cost'], 1000 * 0.01 / 365)
        self.assertEqual(borrow.loc[self.days[3], 'calendar_days'], 3)
        self.assertAlmostEqual(borrow.loc[self.days[3], 'borrow_cost'], 1000 * 0.01 * 3 / 365)
        self.assertAlmostEqual(borrow.loc[self.days[4], 'short_notional_basis'], -result.state.quantities['C'] * 10)

    def test_missing_open_deferred_open_uses_frozen_dollars_current_price(self):
        market = self.market()
        market.loc[market.date.eq(self.days[1]) & market.ticker.eq('A'), 'open'] = None
        market.loc[market.date.ge(self.days[2]) & market.ticker.eq('A'), ['open', 'close']] = 20.0
        result = self.run_engine(market=market)
        fill = result.tables['fills'].query("ticker == 'A'").iloc[0]
        self.assertEqual(fill.execution_date, self.days[2])
        self.assertEqual(fill.signed_quantity, 50.0)
        self.assertEqual(fill.requested_target_notional, 1000.0)
        self.assertTrue(fill.deferred)
        self.assertTrue(pd.isna(result.tables['requested_orders'].query("ticker == 'A'").iloc[0].requested_quantity))

    def test_deferred_closure_retains_quantity_doc_shaped_gap(self):
        targets = self.targets([(self.days[0], {'A': 1.0, 'B': -1.0}), (self.days[2], {'C': 1.0, 'B': -1.0})])
        market = self.market()
        market.loc[market.date.eq(self.days[3]) & market.ticker.eq('A'), ['open', 'close']] = None
        market.loc[market.date.ge(self.days[4]) & market.ticker.eq('A'), ['open', 'close']] = 15.0
        result = self.run_engine(targets, market)
        close = result.tables['fills'][(result.tables['fills'].ticker == 'A') & (result.tables['fills'].signed_quantity < 0)].iloc[0]
        self.assertEqual(close.signed_quantity, -100.0)
        self.assertEqual(close.execution_date, self.days[4])
        self.assertEqual(close.reference_open, 15.0)
        stale = result.tables['daily_positions']
        stale = stale[stale.date.eq(self.days[3]) & stale.ticker.eq('A')].iloc[0]
        self.assertEqual(stale.quantity, 100.0)
        self.assertTrue(stale.stale)
        self.assertEqual(stale.price_observed_on, self.days[2])

    def test_pending_supersession_prevents_duplicate_and_stale_fills(self):
        target = self.targets([(self.days[0], {'A': 1.0, 'B': -1.0}), (self.days[2], {'C': 1.0, 'B': -1.0})])
        market = self.market()
        market.loc[market.ticker.eq('A') & market.date.isin(self.days[1:3]), 'open'] = None
        result = self.run_engine(target, market)
        self.assertFalse(result.tables['fills'].ticker.eq('A').any())
        self.assertIn('superseded_by_new_target', set(result.tables['pending_events'].event))
        self.assertFalse(result.tables['fills'].order_id.duplicated().any())
        self.assertFalse(result.state.pending)

    def test_stale_close_current_open_known_and_later_recovery(self):
        market = self.market()
        market.loc[market.ticker.eq('A') & market.date.eq(self.days[2]), 'close'] = None
        result = self.run_engine(market=market)
        row = result.tables['daily_positions']
        row = row[row.date.eq(self.days[2]) & row.ticker.eq('A')].iloc[0]
        self.assertTrue(row.stale)
        self.assertEqual(row.price_field, 'open')
        self.assertEqual(row.stale_sessions, 0)

    def test_final_signal_unexecuted_outside_data(self):
        target = self.targets([(self.days[0], {'A': 1.0, 'B': -1.0}), (self.days[-2], {'A': 1.0, 'B': -1.0})])
        result = self.run_engine(target, end=self.days[-2])
        market = self.market()
        market = market[market.date.le(self.days[-2])]
        result = self.run_engine(target, market, end=self.days[-2])
        self.assertEqual(result.tables['signal_schedule'].iloc[-1].status, 'unexecuted_outside_market_data')
        self.assertEqual(len(result.tables['fills']), 2)
        self.assertTrue(result.state.quantities)

    def test_gross_and_net_are_separate_paths_and_states(self):
        target = self.targets([(self.days[0], {'A': 1.0, 'B': -1.0}), (self.days[2], {'A': 1.0, 'B': -1.0})])
        gross = self.run_engine(target)
        net = self.run_engine(target, mode='net')
        self.assertGreater(gross.state.nav, net.state.nav)
        self.assertIsNot(gross.state, net.state)
        self.assertEqual(gross.state.commission + gross.state.borrow_cost + gross.state.slippage, 0.0)
        self.assertGreater(net.state.borrow_cost, 0.0)
        self.assertNotEqual(gross.state.quantities['A'], net.state.quantities['A'])

    def test_multiple_missing_sessions_stale_age_and_recovery(self):
        market = self.market()
        mask = market.ticker.eq('A') & market.date.isin(self.days[2:4])
        market.loc[mask, ['open', 'close']] = None
        result = self.run_engine(market=market)
        p = result.tables['daily_positions']
        p = p[p.ticker.eq('A')].set_index('date')
        self.assertEqual(p.loc[self.days[3], 'stale_sessions'], 2)
        self.assertEqual(p.loc[self.days[3], 'stale_calendar_days'], 4)
        self.assertFalse(p.loc[self.days[4], 'stale'])
        self.assertEqual(p.loc[self.days[4], 'price_observed_on'], self.days[4])

    def test_invalid_open_is_never_replaced_by_close_or_last_mark(self):
        for value in (0.0, -10.0, np.nan):
            market = self.market()
            market.loc[market.ticker.eq('A') & market.date.eq(self.days[1]), 'open'] = value
            result = self.run_engine(market=market)
            fill = result.tables['fills'].query("ticker == 'A'").iloc[0]
            self.assertEqual(fill.execution_date, self.days[2])

    def test_turnover_uses_fills_and_drifted_pretrade_nav(self):
        target = self.targets([(self.days[0], {'A': 1.0, 'B': -1.0}), (self.days[2], {'A': 1.0, 'B': -1.0})])
        market = self.market()
        market.loc[market.ticker.eq('A') & market.date.ge(self.days[2]), ['open', 'close']] = 12.0
        result = self.run_engine(target, market)
        later = result.tables['fills'][result.tables['fills'].execution_date.eq(self.days[3])]
        self.assertGreater(len(later), 0)
        self.assertAlmostEqual(later.executed_turnover.sum(), later.executed_notional.sum() / 1200.0)
        np.testing.assert_allclose(later.pre_trade_nav, 1200.0)

    def test_future_extension_and_future_close_do_not_change_earlier_fills(self):
        market = self.market()
        first = self.run_engine(market=market, end=self.days[2])
        market.loc[market.date.ge(self.days[3]), ['open', 'close']] = 999.0
        second = self.run_engine(market=market)
        pd.testing.assert_frame_equal(first.tables['daily_state'], second.tables['daily_state'].iloc[:3].reset_index(drop=True))
        market = self.market()
        market.loc[market.date.eq(self.days[1]), 'close'] = None
        third = self.run_engine(market=market, end=self.days[1])
        np.testing.assert_allclose(first.tables['fills'].signed_quantity, third.tables['fills'].signed_quantity)

    def test_nonpositive_nav_fails_explicitly(self):
        market = self.market()
        market.loc[market.ticker.eq('B') & market.date.ge(self.days[2]), ['open', 'close']] = 100.0
        with self.assertRaises(BacktestError) as error:
            self.run_engine(market=market)
        self.assertIn('NAV', str(error.exception))
        self.assertIn('date', error.exception.context)

    def test_schema_and_bad_keys_information_config(self):
        result = self.run_engine()
        for name, fields in OUTPUT_COLUMNS.items():
            self.assertTrue(set(fields).issubset(result.tables[name]))
        with self.assertRaises(BacktestError):
            MarketBook(pd.concat([self.market(), self.market().iloc[:1]]))
        target = self.targets()
        target['alpha_available_on'] = self.days[1]
        with self.assertRaises(BacktestError):
            self.run_engine(target)
        with self.assertRaises(ValueError):
            self.run_engine(config=replace(self.cfg, cash_interest_rate=0.01))
if __name__ == '__main__':
    unittest.main()
