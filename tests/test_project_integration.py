"""Public-only contracts; never substitute for archived production verification."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import date
from io import StringIO
from pathlib import Path
import importlib.util
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.config import CONFIG
from src.integration import cli, demo
from src.integration.runner import module_main
from src.paths import PROJECT_ROOT, owned_output_path
from src.alpha.walk_forward import fit_model, training_window, available_labels
from src.calendar import ExchangeCalendar


class PublicIntegrationTests(unittest.TestCase):
    def test_help_does_not_require_historical_assets(self):
        with redirect_stdout(StringIO()),self.assertRaises(SystemExit) as result:cli.main(['--help'])
        self.assertEqual(result.exception.code,0)

    def test_default_reports_missing_assets_without_rebuilding(self):
        for flags in ([],['--inspect'],['--report-only'],['--verify']):
            with redirect_stderr(StringIO()) as output,self.assertRaises(SystemExit) as result:cli.main(flags)
            self.assertEqual(result.exception.code,2);self.assertIn('not distributed',output.getvalue())

    def test_module_interfaces_have_explicit_unavailable_diagnostics(self):
        for stage in ('Alpha','Risk','Portfolio','Backtesting','Evaluation'):
            with patch('sys.argv',['module','--inspect']),redirect_stderr(StringIO()) as output,self.assertRaises(SystemExit) as result:module_main(stage)
            self.assertEqual(result.exception.code,2);self.assertIn('automatic_recomputation',output.getvalue())

    def test_unresolved_factor_sources_are_absent(self):
        for name in ('qcd','worldquant','catalog'):
            self.assertIsNone(importlib.util.find_spec('src.alpha.library.'+name))
        self.assertFalse((PROJECT_ROOT/'src/alpha/library/source_definitions.json').exists())

    def test_no_unintended_feature_or_target_lag(self):
        sessions=ExchangeCalendar().sessions(date(2020,1,1),date(2024,2,29))
        window=training_window(sessions,sessions[-1])
        self.assertIsNotNone(window)
        self.assertLess(max(window.fit_dates),min(window.validation_dates))

    def test_only_training_medians_are_used(self):
        index=pd.MultiIndex.from_product([[date(2024,1,2)],['AAA','BBB','CCC','DDD']],names=['date','ticker'])
        x=pd.DataFrame({'custom':[1.,2.,3.,4.],'second':[4.,3.,2.,1.]},index=index);y=pd.Series([.1,.2,.3,.4],index=index)
        fitted=fit_model('ols',x,y,['custom','second'],replace(CONFIG,ml_min_train_rows=3,ml_min_feature_fraction=0.5))
        self.assertAlmostEqual(fitted.medians['custom'],2.5)
        future=x.copy();future.iloc[0,0]=np.nan
        self.assertTrue(np.isfinite(fitted.predict(future)).all())
        self.assertAlmostEqual(fitted.medians['custom'],2.5)

    def test_portable_owned_paths(self):
        with self.assertRaises(ValueError):owned_output_path('../escape.json')
        with self.assertRaises(ValueError):owned_output_path(PROJECT_ROOT/'absolute.json')
        self.assertTrue(owned_output_path('cache/fixture.json').is_relative_to(PROJECT_ROOT))

    def test_demo_is_synthetic_and_independent(self):
        base=owned_output_path('tests/.work');base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temporary,patch('src.paths.PROJECT_ROOT',Path(temporary)),redirect_stdout(StringIO()):
            record=demo.execute()
        self.assertTrue(record['synthetic']);self.assertTrue(record['not_investment_performance'])
        self.assertEqual(record['production_engine_runs'],0);self.assertEqual(record['private_artifacts_read'],0)
        self.assertLess(record['accounting_max_error'],1e-10)


if __name__=='__main__':unittest.main()
