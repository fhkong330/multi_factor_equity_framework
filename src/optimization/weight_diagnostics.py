"""Ex-ante diagnostics only; no realized returns, financing or execution."""
import numpy as np
import pandas as pd
from .weight_config import WEIGHT_CONFIG
from .weights import constraint_diagnostics,OptimizationUnavailable


def portfolio_diagnostics(snapshot,weights,config=WEIGHT_CONFIG):
    w=np.asarray(weights,dtype=float);mu=snapshot.expected_returns;sigma=snapshot.covariance
    checks=constraint_diagnostics(w,snapshot.candidates.side.to_numpy(),config)
    if not checks['valid']:raise OptimizationUnavailable('Target fails independent exposure/bound checks.')
    long=snapshot.candidates.side.eq('long').to_numpy();short=~long
    expected=float(w@mu);variance=float(w@sigma@w)
    if variance<0 or not np.isfinite(variance):raise OptimizationUnavailable('Invalid predicted portfolio variance.')
    b=np.asarray(snapshot.risk.betas);f=np.asarray(snapshot.risk.factor_covariance);d=np.asarray(snapshot.risk.residual_variances)
    exposure=b.T@w;systematic=float(exposure@f@exposure);specific=float((w*w)@d)
    error=abs(variance-systematic-specific)
    if not np.isclose(variance,systematic+specific,atol=1e-12,rtol=1e-10):raise OptimizationUnavailable('Systematic/specific decomposition mismatch.')
    clusters=snapshot.candidates.cluster.to_numpy();cluster_abs=pd.Series(np.abs(w)).groupby(clusters).sum()/np.abs(w).sum()
    cap=config.max_absolute_weight
    return dict(**checks,expected_equity_return=expected,expected_long_contribution=float(w[long]@mu[long]),
        expected_short_contribution=float(w[short]@mu[short]),predicted_monthly_variance=variance,predicted_monthly_volatility=float(np.sqrt(variance)),
        expected_equity_return_to_risk=expected/np.sqrt(variance) if variance>0 else None,
        risk_penalty=config.risk_aversion*.5*variance,mean_variance_utility=expected-config.risk_aversion*.5*variance,
        beta_mkt=float(exposure[0]),beta_smb=float(exposure[1]),beta_hml=float(exposure[2]),
        systematic_variance=systematic,specific_variance=specific,decomposition_error=error,
        systematic_fraction=systematic/variance if variance>0 else None,specific_fraction=specific/variance if variance>0 else None,
        long_weight_hhi=float(np.sum((w[long]/config.long_exposure)**2)),short_weight_hhi=float(np.sum((w[short]/config.short_exposure)**2)),
        cluster_absolute_weight_hhi=float((cluster_abs**2).sum()),maximum_cluster_absolute_share=float(cluster_abs.max()),
        return_units='predicted_20_session_decimal_price_return',variance_units='monthly_decimal_return_squared',
        ratio_definition='expected_signed_equity_book_return/monthly_predicted_volatility; not financed Sharpe',
        covariance_repair='none',raw_weights_retained=True)


def target_changes(frame):
    """Sum |current target-previous target| over ticker UNION; no drift/fills."""
    records=[]
    for strategy,group in frame.groupby('strategy_id'):
        previous=None;previous_date=None
        for day,own in group.groupby('date',sort=True):
            current=own.set_index('ticker').weight
            if current.isna().any():
                previous=None;previous_date=None
                records.append(dict(date=day,strategy_id=strategy,previous_date=None,sum_absolute_target_change=None,half_absolute_target_change=None,status='failed_target_gap'));continue
            if previous is None:total=None
            else:
                union=current.index.union(previous.index)
                total=float((current.reindex(union,fill_value=0)-previous.reindex(union,fill_value=0)).abs().sum())
            records.append(dict(date=day,strategy_id=strategy,previous_date=previous_date,sum_absolute_target_change=total,
                half_absolute_target_change=None if total is None else total/2,status='initial_unavailable' if total is None else 'available',
                convention='primary=sum_abs_changes; half shown separately; target only, no holdings drift or execution'))
            previous=current;previous_date=day
    return pd.DataFrame(records)


def comparison_tables(diagnostics):
    good=diagnostics[diagnostics.status.eq('success')]
    metrics=['expected_equity_return','predicted_monthly_volatility','expected_equity_return_to_risk','mean_variance_utility','risk_penalty',
        'beta_mkt','beta_smb','beta_hml','nonzero_long','nonzero_short','weights_at_cap','long_weight_hhi','short_weight_hhi',
        'cluster_absolute_weight_hhi','systematic_fraction','specific_fraction']
    summary=good.groupby('strategy_id')[metrics].agg(['mean','min','max'])
    summary.columns=['_'.join(c) for c in summary.columns]
    comparisons=[]
    pairs=[('clustering_equal','S4','S1'),('clustering_ratio','S5','S2'),('clustering_utility','S6','S3'),
           ('global_ratio_vs_equal','S2','S1'),('global_utility_vs_equal','S3','S1'),('cluster_ratio_vs_equal','S5','S4'),
           ('cluster_utility_vs_equal','S6','S4'),('global_ratio_vs_utility','S2','S3'),('cluster_ratio_vs_utility','S5','S6')]
    for day,rows in good.groupby('date'):
        lookup=rows.set_index('strategy_id')
        for label,a,b in pairs:
            if a not in lookup.index or b not in lookup.index:continue
            comparisons.append(dict(date=day,comparison=label,strategy_a=a,strategy_b=b,
                **{metric+'_difference':float(lookup.loc[a,metric]-lookup.loc[b,metric]) for metric in metrics}))
    return summary.reset_index(),pd.DataFrame(comparisons)
