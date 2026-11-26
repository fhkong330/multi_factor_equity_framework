"""Public source boundary: never invent, import or regenerate private research."""
import argparse
from contextlib import contextmanager
import json
import sys
from ..safety import offline
from .contracts import IntegrationUnavailable


@contextmanager
def production_guard():
    with offline():
        yield


def execute(*,inspect_only=False,refresh_report=False):
    raise IntegrationUnavailable(
        'Historical research inputs/results and the migrated production factor collection '
        'are not distributed. This public source snapshot cannot validate or replay the '
        'archived production experiment. Use python -B -m src --demo, or the documented '
        'numerical APIs with separately authorized inputs. No acquisition, fitting, '
        'optimization, backtest or report rebuild was started.')


INTERFACES={
    'Alpha':'FactorRegistry, RegisteredFactorCalculator, preprocessing, targets, factor evaluation and walk_forward primitives',
    'Risk':'RollingFF3Estimator, FF3RiskSnapshot, covariance_from_snapshot and RF availability utilities',
    'Portfolio':'AlphaRiskCandidateSelector, PCA/KMeans candidate selection, signed allocation and diagnostics',
    'Backtesting':'engine.run_backtest, BacktestResult, signed cash/holdings/cost accounting',
    'Evaluation':'metrics.evaluate, drawdowns, equivalent_rf and diagnostic mathematics',
}


def module_main(stage):
    parser=argparse.ArgumentParser(description=stage+' source APIs: '+INTERFACES[stage])
    for name in ('inspect','verify','report-only','run-tests'):
        parser.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.run_tests:
        import unittest
        result=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover('tests'))
        if not result.wasSuccessful():raise SystemExit(1)
    print(json.dumps(dict(status='blocked',module=stage,
        message='Archived production cache/report adapters and historical assets are not included. Use the documented source APIs or the synthetic project demo.',
        source_interfaces=INTERFACES[stage],automatic_recomputation=False)),file=sys.stderr)
    raise SystemExit(2)
