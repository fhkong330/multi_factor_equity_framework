"""Concise controlled comparisons and small-sample descriptive mathematics."""
import numpy as np
import pandas as pd
from .config import CONFIG as C


def forecast_statistics(frame):
    valid=frame[frame.valid].copy();p=valid.predicted.to_numpy(float);r=valid.realized.to_numpy(float);n=len(valid)
    error=p-r
    corr=float(np.corrcoef(p,r)[0,1]) if n>1 and np.std(p)>C.denominator_atol and np.std(r)>C.denominator_atol else np.nan
    return dict(valid_observations=n,excluded_observations=len(frame)-n,mean_predicted=float(p.mean()) if n else np.nan,mean_realized=float(r.mean()) if n else np.nan,mean_forecast_error=float(error.mean()) if n else np.nan,MAE=float(np.abs(error).mean()) if n else np.nan,RMSE=float(np.sqrt(np.mean(error**2))) if n else np.nan,pearson_correlation=corr,directional_accuracy=float(np.mean(np.sign(p)==np.sign(r))) if n else np.nan,error_sign='predicted_minus_realized',zero_direction_policy='sign(0)=0; zero matches zero only')


def scaled_volatility(returns, sessions=21.):
    values=np.asarray(returns,float)
    if len(values)<2 or not np.isfinite(values).all() or sessions<=0:return np.nan
    return float(np.std(values,ddof=1)*np.sqrt(sessions))


def controlled_comparisons(performance,trading):
    pairs=[('clustering','S4','S1'),('clustering','S5','S2'),('clustering','S6','S3'),('optimization','S2','S1'),('optimization','S3','S1'),('optimization','S5','S4'),('optimization','S6','S4'),('optimization','S3','S2'),('optimization','S6','S5')]
    metrics=['cumulative_return','annualized_return','annualized_volatility','sharpe','drawdown_magnitude','calmar','cumulative_actual_turnover','commission','slippage','borrowing_cost','total_direct_costs']
    merged=performance.merge(trading,on=['strategy_id','mode'],how='inner');merged['drawdown_magnitude']=merged.maximum_drawdown.abs();rows=[]
    for mode in ('gross','net'):
        lookup=merged[merged['mode'].eq(mode)].set_index('strategy_id')
        for kind,a,b in pairs:
            for metric in metrics:
                av=float(lookup.loc[a,metric]);bv=float(lookup.loc[b,metric]);floor=C.sharpe_relative_floor if metric=='sharpe' else C.denominator_atol
                relative=(av-bv)/bv if av>floor and bv>floor else np.nan
                rows.append(dict(comparison_type=kind,strategy_A=a,strategy_B=b,mode=mode,metric=metric,value_A=av,value_B=bv,absolute_difference_A_minus_B=av-bv,relative_change_A_minus_B_over_B=relative,relative_change_available=np.isfinite(relative),preferred_metric_direction='lower' if metric in ('annualized_volatility','drawdown_magnitude','cumulative_actual_turnover','commission','slippage','borrowing_cost','total_direct_costs') else 'higher',interpretation='controlled descriptive comparison conditional on frozen inputs; not a causal effect'))
    return pd.DataFrame(rows)


def ff3_regression(monthly, factors):
    """Evaluation-only OLS on complete economic months, classical conditional SE."""
    own=monthly[~monthly.partial_period].copy();own['month']=pd.PeriodIndex(own.period,freq='M');ff=factors.copy();ff['month']=pd.to_datetime(ff.date).dt.to_period('M')
    if own.month.duplicated().any() or ff.month.duplicated().any():raise ValueError('Duplicate economic months.')
    merged=own.merge(ff[['month','mkt_rf','smb','hml','rf']],on='month',how='left',validate='one_to_one')
    if merged[['compounded_return','mkt_rf','smb','hml','rf']].isna().any().any():raise ValueError('Missing monthly FF3; no silent month exclusion.')
    x=np.column_stack([np.ones(len(merged)),merged[['mkt_rf','smb','hml']].to_numpy()]);y=(merged.compounded_return-merged.rf).to_numpy()
    if len(y)<=4 or np.linalg.matrix_rank(x)!=4:raise ValueError('Insufficient/full-rank descriptive FF3 sample required.')
    beta=np.linalg.lstsq(x,y,rcond=None)[0];res=y-x@beta;df=len(y)-4;variance=float(res@res/df);se=np.sqrt(np.maximum(0,np.diag(np.linalg.inv(x.T@x))*variance));total=float(np.sum((y-y.mean())**2));r2=1-float(res@res)/total if total>0 else np.nan
    return dict(sample_months=len(y),residual_degrees_of_freedom=df,monthly_intercept=float(beta[0]),beta_mkt=float(beta[1]),beta_smb=float(beta[2]),beta_hml=float(beta[3]),intercept_SE=float(se[0]),beta_mkt_SE=float(se[1]),beta_smb_SE=float(se[2]),beta_hml_SE=float(se[3]),R_squared=r2,residual_variance=variance,first_month=str(merged.month.iloc[0]),last_month=str(merged.month.iloc[-1]),normal_equation_max_error=float(np.abs(x.T@res).max()),uncertainty='classical OLS conditional iid SE; tiny sample, not robust or persistent-alpha evidence',purpose='descriptive realized portfolio exposure only; never historical decisions'),pd.DataFrame(dict(economic_month=merged.month.astype(str),excess_return=y,fitted_excess_return=x@beta,residual=res))
