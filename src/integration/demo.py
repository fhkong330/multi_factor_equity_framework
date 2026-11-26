"""Representative synthetic operations only; no private-data or trained-model use."""
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from ..paths import owned_output_path
from ..data.storage import write_json,fingerprint

ROOT='artifacts/evaluation/integration/demo'


@contextmanager
def synthetic_guard():
    from ..safety import offline
    with offline():
        targets=('src.data.storage.read_json','src.data.storage.read_parquet','pandas.read_csv','pandas.read_parquet','pyarrow.parquet.read_table','src.data.bundle.load_data_bundle','src.optimization.weights.minimize','src.alpha.walk_forward.fit_model','src.risk.ff3.fit_stock','src.risk.ff3.RollingFF3Estimator.fit_date')
        from contextlib import ExitStack
        with ExitStack() as stack:
            for target in targets:
                stack.enter_context(patch(target,side_effect=RuntimeError('Synthetic demo cannot access production inputs or fit/optimize models.')))
            yield


def execute():
    from ..alpha.library.registry import FactorRegistry
    from ..alpha.library.demonstration import register_demonstrations
    from ..alpha.library.calculator import RegisteredFactorCalculator
    from ..alpha.verify_library import synthetic_inputs
    from ..risk.interfaces import FF3RiskSnapshot
    from ..risk.ff3 import covariance_from_snapshot,FACTOR_NAMES,UNITS
    from ..optimization.weights import equal_weights
    from ..optimization.weight_config import WEIGHT_CONFIG
    from ..backtest.engine import run_backtest
    from ..backtest.config import BACKTEST_CONFIG
    from ..evaluation.metrics import evaluate
    from ..calendar import ExchangeCalendar
    with synthetic_guard():
        registry=FactorRegistry();register_demonstrations(registry);factors=RegisteredFactorCalculator(registry).calculate(synthetic_inputs())
        snapshot=FF3RiskSnapshot(date(2024,1,31),('AAA','BBB'),FACTOR_NAMES,((1.,.1,.05),(.5,-.2,.1)),((.0004,0.,0.),(0.,.0001,0.),(0.,0.,.0001)),(.0002,.0003),UNITS)
        covariance,_=covariance_from_snapshot(snapshot)
        weights=equal_weights(np.array(['long','short']),replace(WEIGHT_CONFIG,long_candidates=1,short_candidates=1,max_absolute_weight=1.))
        sessions=ExchangeCalendar().sessions(date(2024,1,31),date(2024,2,15));rows=[]
        for i,day in enumerate(sessions):
            for ticker,drift in [('AAA',.001),('BBB',-.0005)]:
                opening=100*(1+drift*i);close=opening*(1+drift*.5)
                rows.append(dict(date=day,ticker=ticker,open=opening,close=close,adj_close=close,high=max(opening,close)+1,low=min(opening,close)-1,volume=1000.))
        targets=pd.DataFrame([dict(date=sessions[0],strategy_id='S1',ticker=t,weight=float(w)) for t,w in zip(snapshot.tickers,weights)])
        result=run_backtest(targets,pd.DataFrame(rows),sessions,strategy_id='S1',mode='net',start=sessions[0],end=sessions[-1],config=replace(BACKTEST_CONFIG,initial_nav=1000.))
        daily=result.tables['daily_state'];metrics,_=evaluate(daily.nav.to_numpy(),list(daily.date),daily.daily_return.iloc[1:].to_numpy(),np.zeros(len(daily)-1),np.zeros(len(daily)-1))
        root=owned_output_path(ROOT);root.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(factors).to_csv(owned_output_path(ROOT+'/synthetic_factors.csv'),index=False)
        pd.DataFrame(covariance,index=snapshot.tickers,columns=snapshot.tickers).to_csv(owned_output_path(ROOT+'/synthetic_covariance.csv'))
        targets.to_csv(owned_output_path(ROOT+'/synthetic_targets.csv'),index=False)
        daily.to_csv(owned_output_path(ROOT+'/synthetic_daily_accounting.csv'),index=False)
        record=dict(status='passed',synthetic=True,not_investment_performance=True,scope='representative existing factor/risk/weight/accounting/evaluation interfaces; not a trained end-to-end research pipeline',factor_records=len(factors),factor_missing_values=sum(r['value'] is None for r in factors),covariance_shape=list(covariance.shape),signed_weights=list(map(float,weights)),toy_predicted_monthly_volatility=float(np.sqrt(weights@covariance@weights)),initial_toy_NAV=float(daily.nav.iloc[0]),final_toy_NAV=float(daily.nav.iloc[-1]),toy_cumulative_return=metrics['cumulative_return'],toy_PnL=metrics['total_dollar_pnl'],return_observations=metrics['valid_daily_return_count'],accounting_max_error=float(daily.reconciliation_error.abs().max()),synthetic_engine_runs=1,production_engine_runs=0,production_model_fits=0,production_Risk_regressions=0,production_optimizer_calls=0,network_requests=0,credential_access=0,private_artifacts_read=0,annualized_performance_claims=False)
        from ..risk.audit import checksum
        code_root=Path(__file__).resolve().parents[2]
        record.update(synthetic_strategy_label='S1 fixture identifier required by the existing engine; not production S1',input_fingerprint=fingerprint(dict(factor_inputs=[dict(o.market) for o in synthetic_inputs().observations.values()],toy_market=rows,target_weights=list(map(float,weights)),covariance=covariance.tolist())),source_sha256={name:checksum(code_root/name) for name in ('src/integration/demo.py','src/alpha/library/demonstration.py','src/risk/ff3.py','src/optimization/weights.py','src/backtest/engine.py','src/evaluation/metrics.py')})
        write_json(ROOT+'/verification.json',record);print(record);return record
