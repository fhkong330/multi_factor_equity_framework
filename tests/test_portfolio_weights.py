# Public synthetic subset: numerical assertions retained; private orchestration tests are not distributed.
"""Offline signed-weight, numerical-solver and persisted-interface tests."""
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult
from src.paths import owned_output_path
from src.optimization.weight_config import WEIGHT_CONFIG
from src.optimization.weights import feasible_inputs, constraint_diagnostics, equal_weights, return_oriented_start, objective_and_gradient, kkt_diagnostics, allocate, OptimizationUnavailable
from src.optimization.weight_diagnostics import portfolio_diagnostics, target_changes
from src.risk.interfaces import FF3RiskSnapshot
from src.risk.ff3 import FACTOR_NAMES, UNITS

class WeightTests(unittest.TestCase):

    def setUp(self):
        self.cfg = replace(WEIGHT_CONFIG, long_candidates=2, short_candidates=2, max_absolute_weight=0.6)
        self.sides = np.array(['long', 'long', 'short', 'short'])
        self.tickers = ('A', 'B', 'C', 'D')
        self.mu = np.array([0.04, 0.04, -0.02, -0.02])
        self.sigma = np.eye(4) * 0.1

    def test_signed_equal_weight_and_exposure_constraints(self):
        sides = np.array(['long'] * 30 + ['short'] * 30)
        w = equal_weights(sides)
        np.testing.assert_array_equal(w[:30], np.repeat(1 / 30, 30))
        np.testing.assert_array_equal(w[30:], np.repeat(-1 / 30, 30))
        checks = constraint_diagnostics(w, sides)
        self.assertTrue(checks['valid'])
        self.assertAlmostEqual(checks['gross_exposure'], 2)
        self.assertAlmostEqual(checks['net_exposure'], 0)

    def test_feasibility_counts_bounds_and_duplicate_tickers(self):
        with self.assertRaises(OptimizationUnavailable):
            feasible_inputs(self.mu, self.sigma, self.sides, self.tickers, replace(self.cfg, max_absolute_weight=0.4))
        with self.assertRaises(OptimizationUnavailable):
            feasible_inputs(self.mu, self.sigma, self.sides, ('A', 'A', 'C', 'D'), self.cfg)
        with self.assertRaises(OptimizationUnavailable):
            feasible_inputs(self.mu, self.sigma, self.sides, self.tickers, WEIGHT_CONFIG)
        with self.assertRaises(OptimizationUnavailable):
            feasible_inputs(self.mu, self.sigma, self.sides, self.tickers, replace(self.cfg, net_exposure=1.0))

    def test_constraints_validate_signs_and_cap_independently(self):
        self.assertFalse(constraint_diagnostics([0.7, 0.3, -0.5, -0.5], self.sides, self.cfg)['valid'])
        self.assertFalse(constraint_diagnostics([1.1, -0.1, -0.5, -0.5], self.sides, self.cfg)['valid'])
        self.assertFalse(constraint_diagnostics([0.5, 0.5, -0.4, -0.4], self.sides, self.cfg)['valid'])
        self.assertFalse(constraint_diagnostics([np.nan, 0.5, -0.5, -0.5], self.sides, self.cfg)['valid'])

    def test_invalid_covariance_rejected_without_repair(self):
        bad = self.sigma.copy()
        bad[0, 0] = -0.1
        with self.assertRaises(OptimizationUnavailable):
            allocate(self.mu, bad, self.sides, self.tickers, 'max_sharpe', self.cfg)
        bad = self.sigma.copy()
        bad[0, 1] = 0.05
        with self.assertRaises(OptimizationUnavailable):
            allocate(self.mu, bad, self.sides, self.tickers, 'mean_variance', self.cfg)

    def test_objectives_and_verified_analytical_gradients(self):
        w = np.array([0.55, 0.45, -0.48, -0.52])
        mu = np.array([0.06, 0.04, -0.02, 0.01])
        sigma = self.sigma + np.ones((4, 4)) * 0.01
        for method in ('max_sharpe', 'mean_variance'):
            value, gradient = objective_and_gradient(w, mu, sigma, method, self.cfg)
            finite = []
            step = 1e-06
            for i in range(4):
                delta = np.zeros(4)
                delta[i] = step
                finite.append((objective_and_gradient(w + delta, mu, sigma, method, self.cfg)[0] - objective_and_gradient(w - delta, mu, sigma, method, self.cfg)[0]) / (2 * step))
            np.testing.assert_allclose(gradient, finite, atol=1e-09, rtol=1e-06)
            expected = w @ mu
            variance = w @ sigma @ w
            self.assertAlmostEqual(value, expected / np.sqrt(variance) if method == 'max_sharpe' else expected - 2 * variance)

    def test_risk_free_uniform_subtraction_cancels_in_neutral_book(self):
        w = equal_weights(self.sides, self.cfg)
        a = objective_and_gradient(w, self.mu, self.sigma, 'max_sharpe', self.cfg)[0]
        b = objective_and_gradient(w, self.mu - 0.003, self.sigma, 'max_sharpe', self.cfg)[0]
        self.assertAlmostEqual(a, b)

    def test_known_strictly_concave_utility_solution_and_kkt(self):
        mu = np.array([0.041, 0.039, -0.019, -0.021])
        result = allocate(mu, self.sigma, self.sides, self.tickers, 'mean_variance', self.cfg)
        expected = np.array([0.5, 0.5, -0.5, -0.5]) + (mu - np.array([0.04, 0.04, -0.02, -0.02])) / (4 * 0.1)
        self.assertEqual(result.status, 'success')
        np.testing.assert_allclose(result.weights, expected, atol=1e-06)
        self.assertTrue(result.attempts[0]['kkt_passed'])
        self.assertTrue(result.robustness['utility_strictly_concave'])
        self.assertGreaterEqual(result.attempts[0]['improvement_over_equal_weight'], -1e-09)

    def test_known_ratio_solution_and_fixed_two_starts(self):
        result = allocate(self.mu, self.sigma, self.sides, self.tickers, 'max_sharpe', self.cfg)
        self.assertEqual(result.status, 'success')
        np.testing.assert_allclose(result.weights, [0.5, 0.5, -0.5, -0.5], atol=2e-06)
        self.assertEqual([r['start'] for r in result.attempts], ['equal_weight', 'return_oriented'])
        self.assertFalse(result.robustness['global_optimality_claimed'])
        again = allocate(self.mu, self.sigma, self.sides, self.tickers, 'max_sharpe', self.cfg)
        np.testing.assert_array_equal(result.weights, again.weights)

    def test_return_start_deterministic_and_feasible(self):
        mu = np.array([0.06, 0.04, -0.03, -0.01])
        w = return_oriented_start(mu, self.sides, self.tickers, self.cfg)
        np.testing.assert_allclose(w, [0.6, 0.4, -0.6, -0.4])
        self.assertTrue(constraint_diagnostics(w, self.sides, self.cfg)['valid'])

    def fake_result(self, w, success=True):
        return OptimizeResult(x=np.array(w), success=success, status=0 if success else 9, message='fixture', nit=1, nfev=1, njev=1)

    def test_solver_failure_no_equal_weight_substitution(self):
        with patch('src.optimization.weights.minimize', return_value=self.fake_result([0.5, 0.5, -0.5, -0.5], False)):
            result = allocate(self.mu, self.sigma, self.sides, self.tickers, 'max_sharpe', self.cfg)
        self.assertEqual(result.status, 'failed')
        self.assertIsNone(result.weights)
        self.assertTrue(all((not r['valid'] for r in result.attempts)))

    def test_success_status_does_not_override_invalid_constraints(self):
        with patch('src.optimization.weights.minimize', return_value=self.fake_result([0.4, 0.4, -0.4, -0.4])):
            result = allocate(self.mu, self.sigma, self.sides, self.tickers, 'max_sharpe', self.cfg)
        self.assertIsNone(result.weights)
        self.assertTrue(result.attempts[0]['solver_success'])
        self.assertIn('constraint_failure', result.attempts[0]['reason'])

    def test_material_underperformance_is_invalid(self):
        with patch('src.optimization.weights.minimize', return_value=self.fake_result([0.6, 0.4, -0.6, -0.4])):
            result = allocate(self.mu, self.sigma, self.sides, self.tickers, 'max_sharpe', self.cfg)
        self.assertEqual(result.status, 'failed')
        self.assertIn('underperforms', result.attempts[0]['reason'])

    def test_zero_variance_ratio_explicit_failure_and_psd_utility_allowed(self):
        zero = np.zeros((4, 4))
        result = allocate(self.mu, zero, self.sides, self.tickers, 'max_sharpe', self.cfg)
        self.assertEqual(result.status, 'failed')
        self.assertIsNone(result.weights)
        utility = allocate(self.mu, zero, self.sides, self.tickers, 'mean_variance', self.cfg)
        self.assertEqual(utility.status, 'success')
        self.assertFalse(utility.robustness['utility_strictly_concave'])

    def snapshot(self):
        b = np.array([[1.0, 0.2, 0.3], [0.8, 0.4, 0.1], [1.2, -0.1, 0.2], [0.5, 0.2, -0.3]])
        f = np.eye(3) * 0.001
        d = np.array([0.01, 0.02, 0.03, 0.04])
        sigma = b @ f @ b.T + np.diag(d)
        risk = FF3RiskSnapshot(date(2024, 12, 31), self.tickers, FACTOR_NAMES, tuple(map(tuple, b)), tuple(map(tuple, f)), tuple(d), UNITS, date(2021, 11, 1), date(2024, 10, 31), date(2024, 10, 31), date(2024, 12, 1), False, (36,) * 4)
        frame = pd.DataFrame(dict(date=date(2024, 12, 31), ticker=self.tickers, side=self.sides, cluster=[0, 0, 1, 1], prediction=self.mu, units='decimal_price_return', alpha_available_on=date(2024, 12, 31), feature_observed_through=date(2024, 12, 30)))
        return SimpleNamespace(as_of=date(2024, 12, 31), alpha_experiment_id='task5f1:quality:ols:fwd_ret_20d', candidates=frame, expected_returns=self.mu, risk=risk, covariance=sigma, tickers=self.tickers, provenance={'fixture': True})

    def test_factor_exposure_and_variance_decomposition(self):
        snapshot = self.snapshot()
        w = equal_weights(self.sides, self.cfg)
        result = portfolio_diagnostics(snapshot, w, self.cfg)
        expected = np.array(snapshot.risk.betas).T @ w
        np.testing.assert_allclose([result['beta_mkt'], result['beta_smb'], result['beta_hml']], expected)
        self.assertAlmostEqual(result['systematic_variance'] + result['specific_variance'], w @ snapshot.covariance @ w)
        self.assertAlmostEqual(result['expected_long_contribution'] + result['expected_short_contribution'], w @ self.mu)
        self.assertAlmostEqual(result['mean_variance_utility'], result['expected_equity_return'] - result['risk_penalty'])

    def test_target_changes_use_union_and_report_both_conventions(self):
        frame = pd.DataFrame([dict(date=date(2024, 1, 31), strategy_id='S1', ticker=t, weight=w) for t, w in [('A', 1.0), ('B', -1.0)]] + [dict(date=date(2024, 2, 29), strategy_id='S1', ticker=t, weight=w) for t, w in [('A', 1.0), ('C', -1.0)]])
        result = target_changes(frame)
        self.assertTrue(pd.isna(result.iloc[0].sum_absolute_target_change))
        self.assertEqual(result.iloc[1].sum_absolute_target_change, 2.0)
        self.assertEqual(result.iloc[1].half_absolute_target_change, 1.0)
if __name__ == '__main__':
    unittest.main()
