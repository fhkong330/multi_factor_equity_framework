# Public synthetic subset: numerical assertions retained; private orchestration tests are not distributed.
"""Offline numerical FF3, causality, alignment and cache regression tests."""
from dataclasses import replace
from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.config import RISK_CONFIG, RISK_ESTIMATION_CONFIG
from src.paths import owned_output_path
from src.data.storage import write_json, fingerprint
from src.risk.ff3 import RollingFF3Estimator, fit_stock, factor_frame, factor_covariance, estimation_window, covariance_from_snapshot, validate_covariance, latest_available_rf, historical_rf, RiskUnavailable, UnavailableTickers, FACTOR_NAMES, audit_information
from src.risk.audit import checksum

class FF3Tests(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(13)
        self.months = pd.period_range('2020-01', '2022-12', freq='M')
        x = rng.normal(0, 0.04, (36, 3))
        rf = np.where(np.arange(36) % 2, 0.0, 0.001)
        self.factors = pd.DataFrame({'date': [m.end_time.date() for m in self.months], 'mkt_rf': x[:, 0], 'smb': x[:, 1], 'hml': x[:, 2], 'rf': rf})
        self.b = np.array([1.2, -0.4, 0.7])
        self.x = x
        self.y = 0.003 + x @ self.b + rf
        self.returns = pd.DataFrame({'date': self.factors.date, 'ticker': 'A', 'return_value': self.y, 'interior_missing_sessions': 0})
        self.day = date(2023, 2, 28)

    def model(self, returns=None, factors=None):
        return RollingFF3Estimator(self.returns if returns is None else returns, self.factors if factors is None else factors)

    def test_known_ols_coefficients_intercept_and_zero_rf(self):
        row = self.model().fit_date(self.day).exposures.iloc[0]
        np.testing.assert_allclose(row[['beta_mkt', 'beta_smb', 'beta_hml']].to_numpy(dtype=float), self.b, atol=1e-12)
        self.assertAlmostEqual(row.intercept, 0.003)
        self.assertAlmostEqual(row.r_squared, 1.0)
        self.assertEqual(row.status, 'success')
        self.assertEqual(row.residual_df, 32)
        self.assertEqual(historical_rf(self.factors).rf.eq(0).sum(), 18)

    def test_residual_variance_correct_df_and_sample(self):
        noise = np.random.default_rng(42).normal(0, 0.02, 36)
        returns = self.returns.copy()
        returns['return_value'] += noise
        row = self.model(returns).fit_date(self.day).exposures.iloc[0]
        x = np.column_stack([np.ones(36), self.x])
        y = returns.return_value - self.factors.rf
        coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
        res = y - x @ coefficients
        self.assertAlmostEqual(row.residual_sse, float(res @ res))
        self.assertAlmostEqual(row.specific_variance, float(res @ res) / 32)

    def test_minimum_24_and_missing_pairs_no_window_extension(self):
        returns = self.returns.copy()
        returns.loc[:11, 'return_value'] = np.nan
        row = self.model(returns).fit_date(self.day).exposures.iloc[0]
        self.assertEqual(row.nobs, 24)
        self.assertEqual(row.residual_df, 20)
        self.assertEqual(row.status, 'success')
        returns.loc[12, 'return_value'] = np.nan
        row = self.model(returns).fit_date(self.day).exposures.iloc[0]
        self.assertEqual(row.nobs, 23)
        self.assertEqual(row.status, 'insufficient_history')
        self.assertTrue(pd.isna(row.specific_variance))

    def test_rank_deficiency_excluded(self):
        factors = self.factors.copy()
        factors['hml'] = 2 * factors.smb
        row = self.model(factors=factors).fit_date(self.day).exposures.iloc[0]
        self.assertEqual(row.status, 'rank_deficient')
        self.assertLess(row.design_rank, 4)

    def test_finite_pair_filtering(self):
        factors = factor_frame(self.factors)
        factors.iloc[0, factors.columns.get_loc('rf')] = np.inf
        y = self.y.copy()
        y[1] = np.inf
        result = fit_stock(y, factors)
        self.assertEqual(result['nobs'], 34)
        self.assertEqual(result['status'], 'success')

    def test_exact_window_and_strict_publication_cutoff(self):
        factors = factor_frame(self.factors)
        window = estimation_window(factors, date(2023, 2, 1))
        self.assertEqual(str(window[-1]), '2022-11')
        self.assertEqual(len(window), 36)
        window = estimation_window(factors, date(2023, 2, 2))
        self.assertEqual(str(window[0]), '2020-01')
        self.assertEqual(str(window[-1]), '2022-12')
        estimate = self.model().fit_date(self.day)
        self.assertLess(estimate.metadata['assumed_available_on'], self.day)
        self.assertFalse(estimate.metadata['window_extended'])
        self.assertFalse(estimate.metadata['alpha_purge_applied'])

    def test_declared_availability_cannot_override_assumption(self):
        factors = self.factors.copy()
        factors['assumed_available_on'] = date(2020, 1, 1)
        with self.assertRaises(ValueError):
            self.model(factors=factors)

    def test_common_factor_covariance_excludes_rf_and_ddof1(self):
        factors = factor_frame(self.factors)
        matrix, info = factor_covariance(factors)
        np.testing.assert_allclose(matrix, np.cov(self.x, rowvar=False, ddof=1), rtol=1e-14)
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(info['factor_observations'], 36)
        factors['rf'] = 999.0
        other, _ = factor_covariance(factors)
        np.testing.assert_array_equal(other, matrix)

    def test_insufficient_factor_history_explicit(self):
        factors = self.factors.copy()
        factors.loc[0, 'mkt_rf'] = np.nan
        estimate = self.model(factors=factors).fit_date(self.day)
        self.assertEqual(estimate.metadata['status'], 'factor_covariance_unavailable')
        self.assertEqual(estimate.exposures.iloc[0].status, 'factor_covariance_unavailable')
        with self.assertRaises(RiskUnavailable):
            estimate.snapshot()

    def two_stocks(self):
        second = self.returns.copy()
        second['ticker'] = 'B'
        second['return_value'] = self.factors.rf + 0.01 + self.x @ np.array([0.5, 0.2, -0.1]) + np.linspace(-0.01, 0.01, 36)
        return self.model(pd.concat([self.returns, second], ignore_index=True)).fit_date(self.day)

    def test_B_order_no_intercept_D_alignment_and_reconstruction(self):
        estimate = self.two_stocks()
        snapshot = estimate.snapshot(('B', 'A'))
        self.assertEqual(snapshot.tickers, ('B', 'A'))
        self.assertEqual(snapshot.factor_names, FACTOR_NAMES)
        b = np.array(snapshot.betas)
        f = np.array(snapshot.factor_covariance)
        d = np.array(snapshot.residual_variances)
        self.assertEqual(b.shape, (2, 3))
        self.assertEqual(d.shape, (2,))
        matrix, info = covariance_from_snapshot(snapshot)
        np.testing.assert_allclose(matrix, b @ f @ b.T + np.diag(d))
        self.assertTrue(info['psd_passed'])
        reverse, _ = covariance_from_snapshot(estimate.snapshot(('A', 'B')))
        np.testing.assert_allclose(matrix, reverse[::-1, ::-1])

    def test_unavailable_requested_tickers_not_silently_dropped(self):
        estimate = self.two_stocks()
        with self.assertRaises(UnavailableTickers) as caught:
            estimate.snapshot(('A', 'UNKNOWN'))
        self.assertEqual(caught.exception.reasons, (('UNKNOWN', 'unknown_ticker'),))
        result = estimate.snapshot(('B', 'UNKNOWN', 'A'), allow_unavailable=True)
        self.assertEqual(result.tickers, ('B', 'A'))
        self.assertEqual(result.unavailable_tickers, (('UNKNOWN', 'unknown_ticker'),))
        with self.assertRaises(ValueError):
            estimate.snapshot(('A', 'A'))

    def test_dimension_and_negative_specific_variance_rejected(self):
        snapshot = self.two_stocks().snapshot(('A', 'B'))
        with self.assertRaises(ValueError):
            covariance_from_snapshot(replace(snapshot, residual_variances=(1.0,)))
        with self.assertRaises(RiskUnavailable):
            covariance_from_snapshot(replace(snapshot, residual_variances=(-1.0, 1.0)))

    def test_covariance_validation_and_documented_roundoff_tolerance(self):
        validate_covariance([[1.0, 1.0 + 1e-14], [1.0 + 1e-14, 1.0]])
        with self.assertRaises(RiskUnavailable):
            validate_covariance(np.diag([-1e-14, 1.0]))
        with self.assertRaises(RiskUnavailable):
            validate_covariance(np.diag([-0.0001, 1.0]))
        with self.assertRaises(RiskUnavailable):
            validate_covariance([[1.0, 0.5], [0.0, 1.0]])
        with self.assertRaises(RiskUnavailable):
            validate_covariance([[np.nan]])
        result = validate_covariance(np.zeros((3, 3)))
        self.assertIsNone(result['condition_number'])
        self.assertEqual(result['stabilization'], 'none')

    def test_zero_specific_variance_retained_without_floor(self):
        returns = self.returns.copy()
        returns['return_value'] = self.factors.rf
        row = self.model(returns).fit_date(self.day).exposures.iloc[0]
        self.assertEqual(row.specific_variance, 0.0)
        self.assertEqual(row.specific_variance_status, 'zero')
        self.assertTrue(pd.isna(row.r_squared))
        self.assertEqual(row.r_squared_status, 'constant_excess_return')

    def test_interior_gaps_retained_and_counted(self):
        returns = self.returns.copy()
        returns.loc[10, 'interior_missing_sessions'] = 1
        row = self.model(returns).fit_date(self.day).exposures.iloc[0]
        self.assertEqual(row.nobs, 36)
        self.assertEqual(row.included_months_with_interior_gaps, 1)

    def test_rf_interface_never_uses_future_and_keeps_zero(self):
        result = latest_available_rf(self.factors, date(2023, 2, 1))
        self.assertEqual(result['observation_month'], date(2022, 11, 30))
        result = latest_available_rf(self.factors, date(2023, 2, 2))
        self.assertEqual(result['observation_month'], date(2022, 12, 31))
        self.assertEqual(result['rf'], 0.0)
        self.assertFalse(result['availability_verified'])

    def test_future_extension_invariance(self):
        before = self.model().fit_date(self.day)
        future = self.factors.iloc[:12].copy()
        future['date'] = [m.end_time.date() for m in pd.period_range('2023-01', '2023-12', freq='M')]
        future[['mkt_rf', 'smb', 'hml', 'rf']] = 1000.0
        future_returns = self.returns.iloc[:12].copy()
        future_returns['date'] = future.date
        future_returns['return_value'] = -999.0
        after = self.model(pd.concat([self.returns, future_returns]), pd.concat([self.factors, future])).fit_date(self.day)
        pd.testing.assert_frame_equal(before.exposures, after.exposures)
        np.testing.assert_array_equal(before.factors, after.factors)

    def test_duplicate_month_and_non_month_end_rejected(self):
        with self.assertRaises(ValueError):
            self.model(pd.concat([self.returns, self.returns.iloc[:1]]))
        factors = self.factors.copy()
        factors.loc[0, 'date'] = date(2020, 1, 30)
        with self.assertRaises(ValueError):
            self.model(factors=factors)

    def test_actual_paired_month_and_residual_audit_detects_tampering(self):
        model = self.model()
        estimate = model.fit_date(self.day)
        evidence = audit_information(estimate, model)
        self.assertTrue(evidence['paired_month_audit_passed'])
        self.assertEqual(evidence['paired_records_checked'], 1)
        estimate.exposures.loc[0, 'paired_months'] = '2023-01'
        with self.assertRaises(ValueError):
            audit_information(estimate, model)
        estimate = model.fit_date(self.day)
        estimate.exposures.loc[0, 'specific_variance'] = 100.0
        with self.assertRaises(ValueError):
            audit_information(estimate, model)

    def test_monthly_contract_separate_from_forward_targets(self):
        from src.contracts import MonthlyRiskReturnRow, ReturnRow
        from src.risk.interfaces import FF3RiskEstimator
        from typing import get_type_hints
        self.assertIn('previous_endpoint', MonthlyRiskReturnRow.__annotations__)
        self.assertNotIn('target_id', MonthlyRiskReturnRow.__annotations__)
        self.assertIn('target_id', ReturnRow.__annotations__)
        self.assertIn('MonthlyRiskReturnRow', str(get_type_hints(FF3RiskEstimator.estimate)['returns']))
if __name__ == '__main__':
    unittest.main()
