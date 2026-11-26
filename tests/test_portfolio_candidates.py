# Public synthetic subset: numerical assertions retained; private orchestration tests are not distributed.
"""Offline tests for alignment, deterministic clustering/quotas and saved-input isolation."""
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.optimization.config import PORTFOLIO_CONFIG
from src.optimization.candidates import align_inputs, rank_universe, cluster_month, choose_global, choose_clustered, AlphaRiskCandidateSelector, CandidateUnavailable
from src.risk.interfaces import FF3RiskSnapshot
from src.risk.ff3 import FACTOR_NAMES, UNITS
from src.paths import owned_output_path

class CandidateTests(unittest.TestCase):

    def setUp(self):
        self.day = date(2024, 12, 31)
        rng = np.random.default_rng(7)
        self.n = 100
        self.frame = pd.DataFrame({'date': self.day, 'ticker': [f'T{i:03}' for i in range(self.n)], 'prediction': np.linspace(-0.1, 0.1, self.n), 'beta_mkt': rng.normal(1, 0.4, self.n), 'beta_smb': rng.normal(0, 0.6, self.n), 'beta_hml': rng.normal(0, 0.6, self.n)})
        self.pred = self.frame[['date', 'ticker', 'prediction']].assign(available_on=self.day, feature_observed_through=date(2024, 12, 30), units='decimal_price_return', experiment_completion='complete', train_label_end=None, validation_label_end=None)
        self.risk = FF3RiskSnapshot(self.day, tuple(self.frame.ticker), FACTOR_NAMES, tuple(map(tuple, self.frame[['beta_mkt', 'beta_smb', 'beta_hml']].to_numpy())), tuple(map(tuple, np.eye(3) * 0.001)), tuple([0.01] * self.n), UNITS, date(2021, 11, 1), date(2024, 10, 31), date(2024, 10, 31), date(2024, 12, 1), False, tuple([36] * self.n))

    def test_alignment_information_and_no_forward_label_requirement(self):
        aligned, excluded = align_inputs(self.pred, self.risk, self.day)
        self.assertEqual(len(aligned), 100)
        self.assertEqual(len(excluded), 0)
        self.assertTrue(aligned.execution_date.isna().all())
        self.assertTrue(aligned.train_label_end.isna().all())
        self.assertEqual(aligned.date.iloc[-1], date(2024, 12, 31))

    def test_date_duplicate_and_units_mismatches_rejected(self):
        with self.assertRaises(ValueError):
            align_inputs(self.pred, replace(self.risk, as_of=date(2024, 11, 29)), self.day)
        with self.assertRaises(ValueError):
            align_inputs(pd.concat([self.pred, self.pred.iloc[:1]]), self.risk, self.day)
        with self.assertRaises(ValueError):
            align_inputs(self.pred.assign(units='standardized_factor_score'), self.risk, self.day)
        with self.assertRaises(ValueError):
            align_inputs(self.pred.assign(experiment_completion='partial'), self.risk, self.day)

    def test_unavailable_nonfinite_and_missing_risk_reasons(self):
        pred = self.pred.copy()
        pred.loc[0, 'prediction'] = np.inf
        pred.loc[1, 'available_on'] = self.day + timedelta(days=1)
        pred.loc[2, 'feature_observed_through'] = self.day
        pred.loc[3, 'train_label_end'] = self.day
        risk = replace(self.risk, tickers=self.risk.tickers[:-1], betas=self.risk.betas[:-1], residual_variances=self.risk.residual_variances[:-1], observation_counts=self.risk.observation_counts[:-1], unavailable_tickers=(('T099', 'insufficient_history'),))
        aligned, excluded = align_inputs(pred, risk, self.day)
        self.assertEqual(len(aligned), 95)
        reasons = excluded.set_index('ticker').reasons
        self.assertIn('nonfinite_prediction', reasons['T000'])
        self.assertIn('alpha_unavailable', reasons['T001'])
        self.assertIn('risk_insufficient_history', reasons['T099'])

    def test_risk_publication_and_nonfinite_exposures(self):
        with self.assertRaises(ValueError):
            align_inputs(self.pred, replace(self.risk, assumed_available_on=self.day), self.day)
        beta = list(self.risk.betas)
        beta[0] = (np.nan, 1.0, 1.0)
        aligned, excluded = align_inputs(self.pred, replace(self.risk, betas=tuple(beta)), self.day)
        self.assertEqual(len(aligned), 99)
        self.assertIn('invalid_risk', excluded.iloc[0].reasons)

    def test_total_order_ties_top_bottom_disjoint_and_no_sign_filter(self):
        tied = self.frame.assign(prediction=0.1)
        result = choose_global(tied)
        self.assertEqual(result[result.side.eq('long')].ticker.tolist(), [f'T{i:03}' for i in range(30)])
        self.assertEqual(result[result.side.eq('short')].ticker.tolist(), [f'T{i:03}' for i in range(99, 69, -1)])
        self.assertFalse(result.ticker.duplicated().any())
        self.assertTrue(result.prediction.gt(0).all())
        self.assertEqual(choose_global(self.frame).query("side=='long'").ticker.iloc[0], 'T099')

    def test_insufficient_universe_explicit(self):
        with self.assertRaises(CandidateUnavailable):
            choose_global(self.frame.iloc[:59])

    def test_scaler_pca_determinism_and_whitelisted_beta_inputs(self):
        first, meta = cluster_month(self.frame)
        second, again = cluster_month(self.frame.sample(frac=1, random_state=1))
        pd.testing.assert_frame_equal(first.reset_index(drop=True), second.reset_index(drop=True))
        z = first[['standardized_beta_mkt', 'standardized_beta_smb', 'standardized_beta_hml']].to_numpy()
        np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-14)
        np.testing.assert_allclose(z.std(axis=0), 1, atol=1e-14)
        self.assertEqual(np.array(meta['pca_loadings']).shape, (2, 3))
        self.assertEqual(len(meta['cluster_centers']), 5)
        altered = self.frame.assign(prediction=-self.frame.prediction, intercept=999.0, r_squared=-5.0, future_return=1000.0)
        third, other = cluster_month(altered)
        pd.testing.assert_series_equal(first.set_index('ticker').cluster.sort_index(), third.set_index('ticker').cluster.sort_index())
        self.assertEqual(meta['pca_loadings'], other['pca_loadings'])

    def test_monthly_independence_and_future_extension(self):
        before, _ = cluster_month(self.frame)
        future = self.frame.copy()
        future['date'] = date(2025, 1, 31)
        future['prediction'] = 999.0
        future['beta_mkt'] = 999.0
        extended = pd.concat([self.frame, future], ignore_index=True)
        after, _ = cluster_month(extended[extended.date.eq(self.day)])
        pd.testing.assert_frame_equal(before, after)
        with self.assertRaises(ValueError):
            cluster_month(extended)
        pd.testing.assert_frame_equal(choose_global(before), choose_global(after))
        pd.testing.assert_frame_equal(choose_clustered(before)[0], choose_clustered(after)[0])

    def small_cluster_frame(self):
        frame = self.frame.copy()
        frame['cluster'] = np.repeat(range(5), [1, 3, 8, 20, 68])
        return frame

    def test_small_cluster_redistribution_exact_counts_and_capacity(self):
        frame = self.small_cluster_frame()
        result, quotas, events = choose_clustered(frame)
        self.assertEqual(result.side.value_counts().to_dict(), {'long': 30, 'short': 30})
        self.assertFalse(result.ticker.duplicated().any())
        self.assertTrue((quotas.actual_long + quotas.actual_short <= quotas['size']).all())
        self.assertGreater(len(events), 0)
        self.assertTrue(events.capacity_after.ge(0).all())
        again, _, ev = choose_clustered(frame.sample(frac=1, random_state=42))
        pd.testing.assert_frame_equal(result, again)
        pd.testing.assert_frame_equal(events, ev)

    def test_exact_sixty_universe_even_with_tiny_clusters(self):
        frame = self.frame.iloc[:60].copy()
        frame['cluster'] = np.repeat(range(5), [1, 1, 1, 1, 56])
        result, quota, events = choose_clustered(frame)
        self.assertEqual(len(result), 60)
        self.assertEqual(result.ticker.nunique(), 60)
        self.assertEqual(result.side.eq('long').sum(), 30)
        self.assertEqual(result.side.eq('short').sum(), 30)

    def test_existing_selector_protocol_is_implemented(self):
        selector = AlphaRiskCandidateSelector()
        result = selector.select(self.pred.to_dict('records'), self.risk, as_of=self.day, diversification='none')
        self.assertEqual(len(result), 60)
        self.assertEqual(set(result[0]), {'date', 'ticker', 'side'})
if __name__ == '__main__':
    unittest.main()
