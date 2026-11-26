# Public synthetic subset: numerical assertions retained; private orchestration tests are not distributed.
"""Known-answer offline evaluation tests; no original project runtime imports."""
from datetime import date as D
from pathlib import Path
import math
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.evaluation.metrics import evaluate, drawdowns, equivalent_rf, period_returns
from src.calendar import ExchangeCalendar
from src.paths import owned_output_path
from src.data.storage import write_json, fingerprint
from src.risk.audit import checksum

class EvaluationTests(unittest.TestCase):

    def test_geometric_annual_return_and_anchor_exclusion(self):
        m, dd = evaluate([100, 110, 99], [D(2024, 1, 2), D(2024, 1, 3), D(2024, 1, 4)], [0.1, -0.1], [0, 0], [0, 0])
        self.assertAlmostEqual(m['cumulative_return'], -0.01)
        self.assertAlmostEqual(m['annualized_return'], 0.99 ** 126 - 1)
        self.assertAlmostEqual(m['annualized_volatility'], math.sqrt(0.02) * math.sqrt(252))
        self.assertEqual(m['valid_daily_return_count'], 2)
        self.assertAlmostEqual(dd[-1], -0.1)

    def test_first_return_loss_drawdown_includes_initial_peak(self):
        dd, info = drawdowns([100, 90, 95], [D(2024, 1, 2), D(2024, 1, 3), D(2024, 1, 4)])
        self.assertAlmostEqual(info['maximum_drawdown'], -0.1)
        self.assertEqual(info['peak_date'], D(2024, 1, 2))
        self.assertIsNone(info['recovery_date'])
        self.assertFalse(info['recovered'])
        self.assertEqual(info['drawdown_duration_sessions'], 2)

    def test_recovery_duration_and_ties(self):
        _, m = drawdowns([100, 100, 80, 100], [D(2024, 1, d) for d in (2, 3, 4, 5)])
        self.assertEqual(m['peak_date'], D(2024, 1, 3))
        self.assertEqual(m['recovery_date'], D(2024, 1, 5))
        self.assertEqual(m['drawdown_duration_sessions'], 2)

    def test_no_drawdown_or_fabricated_recovery(self):
        _, m = drawdowns([100, 101], [D(2024, 1, 2), D(2024, 1, 3)])
        self.assertEqual(m['maximum_drawdown'], 0)
        self.assertIsNone(m['trough_date'])
        self.assertIsNone(m['recovery_date'])

    def test_sharpe_tracking_error_information_ratio(self):
        r = np.array([0.01, -0.02, 0.03])
        rf = np.array([0.001, 0.002, 0.003])
        b = np.array([0.005, -0.01, 0.02])
        nav = np.r_[100, 100 * np.cumprod(1 + r)]
        m, _ = evaluate(nav, [D(2024, 1, d) for d in (2, 3, 4, 5)], r, rf, b)
        self.assertAlmostEqual(m['sharpe'], np.mean(r - rf) / np.std(r - rf, ddof=1) * np.sqrt(252))
        self.assertAlmostEqual(m['tracking_error'], np.std(r - b, ddof=1) * np.sqrt(252))
        self.assertAlmostEqual(m['information_ratio'], np.mean(r - b) / np.std(r - b, ddof=1) * np.sqrt(252))

    def test_undefined_zero_denominators_and_small_samples(self):
        m, _ = evaluate([100, 100, 100], [D(2024, 1, d) for d in (2, 3, 4)], [0, 0], [0, 0], [0, 0])
        for key in ('sharpe', 'information_ratio', 'calmar'):
            self.assertTrue(np.isnan(m[key]))
        self.assertEqual(m['tracking_error'], 0)
        m, _ = evaluate([100, 101], [D(2024, 1, 2), D(2024, 1, 3)], [0.01], [0], [0])
        self.assertTrue(np.isnan(m['annualized_volatility']))
        self.assertTrue(np.isnan(m['sharpe']))

    def test_missing_inputs_and_length_mismatch_fail(self):
        for r in ([np.nan], [0.01, 0.02]):
            with self.assertRaises(ValueError):
                evaluate([100, 101], [D(2024, 1, 2), D(2024, 1, 3)], r, [0], [0])

    def test_full_month_rf_compounds_and_zero_preserved(self):
        calendar = ExchangeCalendar()
        days = calendar.sessions(D(2024, 1, 1), D(2024, 2, 29))
        monthly = pd.DataFrame(dict(date=[D(2024, 1, 31), D(2024, 2, 29)], rf=[0.004, 0.0]))
        daily, checks = equivalent_rf(monthly, days, calendar)
        jan = daily[daily.economic_month.eq('2024-01')]
        self.assertEqual(len(jan), 21)
        self.assertAlmostEqual(np.prod(1 + jan.equivalent_daily_rf) - 1, 0.004)
        self.assertTrue(daily[daily.economic_month.eq('2024-02')].equivalent_daily_rf.eq(0).all())
        self.assertTrue(checks.reconstruction_error.abs().le(1e-14).all())

    def test_partial_month_uses_full_month_denominator(self):
        calendar = ExchangeCalendar()
        monthly = pd.DataFrame(dict(date=[D(2024, 1, 31)], rf=[0.004]))
        daily, checks = equivalent_rf(monthly, [D(2024, 1, 30), D(2024, 1, 31)], calendar)
        self.assertTrue(checks.partial_evaluation_month.iloc[0])
        self.assertEqual(daily.full_month_session_count.iloc[0], 21)
        self.assertAlmostEqual(daily.equivalent_daily_rf.iloc[0], 1.004 ** (1 / 21) - 1)

    def test_rf_missing_duplicate_and_off_calendar_rejected(self):
        calendar = ExchangeCalendar()
        monthly = pd.DataFrame(dict(date=[D(2024, 1, 31)], rf=[0.004]))
        for frame, days in [(pd.concat([monthly, monthly]), [D(2024, 1, 2)]), (monthly, [D(2024, 1, 1)]), (monthly, [D(2024, 2, 1)])]:
            with self.assertRaises(ValueError):
                equivalent_rf(frame, days, calendar)

    def test_partial_year_labels(self):
        calendar = ExchangeCalendar()
        frame = pd.DataFrame(dict(date=[D(2023, 3, 1), D(2023, 3, 2)], portfolio_return=[0.1, -0.1]))
        result = period_returns(frame, calendar, 'Y')
        self.assertTrue(result.partial_period.iloc[0])
        self.assertAlmostEqual(result.compounded_return.iloc[0], -0.01)
if __name__ == '__main__':
    unittest.main()
