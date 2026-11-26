"""Causal monthly FF3 OLS and B/F/D snapshots; no original-project dependency."""
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from ..config import RISK_CONFIG, RISK_ESTIMATION_CONFIG
from .audit import assumed_available_on
from .interfaces import FF3RiskSnapshot

FACTOR_COLUMNS=('mkt_rf','smb','hml')
FACTOR_NAMES=('MKT-RF','SMB','HML')
BETA_COLUMNS=('beta_mkt','beta_smb','beta_hml')
UNITS='monthly_decimal_return_squared'


class RiskUnavailable(ValueError):
    pass


class UnavailableTickers(RiskUnavailable):
    def __init__(self,reasons):
        self.reasons=reasons
        super().__init__(f'Requested risk estimates unavailable: {reasons}')


def monthly_frame(frame,required,*,ticker=False):
    result=pd.DataFrame(frame).copy()
    missing=set(required)-set(result)
    if missing:raise ValueError(f'Missing monthly columns: {sorted(missing)}')
    dates=pd.to_datetime(result['date'],errors='raise')
    if dates.isna().any() or not dates.dt.is_month_end.all() or (dates.dt.normalize()!=dates).any():
        raise ValueError('Use calendar month-end observation dates without times.')
    result['month']=dates.dt.to_period('M')
    keys=['month','ticker'] if ticker else ['month']
    if result.duplicated(keys).any():raise ValueError('Duplicate monthly keys.')
    if ticker and (result.ticker.isna().any() or not result.ticker.map(lambda x:isinstance(x,str) and bool(x)).all()):
        raise ValueError('Nonempty string tickers required.')
    for column in required:
        if column not in ('date','ticker'):
            result[column]=pd.to_numeric(result[column],errors='raise')
    return result.sort_values(keys).reset_index(drop=True)


def factor_frame(frame,config=RISK_CONFIG):
    result=monthly_frame(frame,('date',*FACTOR_COLUMNS,'rf'))
    expected=result.month.map(lambda m:assumed_available_on(m,config.ff3_complete_intervening_months))
    if 'assumed_available_on' in result:
        supplied=pd.to_datetime(result.assumed_available_on).dt.date
        if not supplied.eq(expected).all():raise ValueError('FF3 assumed availability disagrees with configuration.')
    result['assumed_available_on']=expected
    # available_on is original historical-release metadata, not overwritten.
    return result.set_index('month',drop=False)


def estimation_window(factors,as_of,config=RISK_CONFIG):
    if type(as_of) is not date:raise ValueError('Use an explicit decision date.')
    known=factors.loc[factors.assumed_available_on.map(lambda d:d<as_of)]
    if known.empty:raise RiskUnavailable('No assumed-available FF3 observation month.')
    latest=known.index.max()
    return pd.period_range(end=latest,periods=config.lookback_months,freq='M')


def validate_covariance(matrix,config=RISK_ESTIMATION_CONFIG):
    array=np.asarray(matrix,dtype=float)
    if array.ndim!=2 or array.shape[0]!=array.shape[1] or not len(array) or not np.isfinite(array).all():
        raise RiskUnavailable('Covariance must be a nonempty finite square matrix.')
    symmetry_error=float(np.max(np.abs(array-array.T)))
    if not np.allclose(array,array.T,atol=config.symmetry_atol,rtol=config.symmetry_rtol):
        raise RiskUnavailable('Substantively asymmetric covariance; no repair applied.')
    eigenvalues=np.linalg.eigvalsh(array)
    smallest=float(eigenvalues[0]);largest=float(eigenvalues[-1])
    tolerance=config.psd_atol+config.psd_rtol*float(np.max(np.abs(eigenvalues)))
    if smallest < -tolerance or np.min(np.diag(array)) < 0:
        raise RiskUnavailable('Substantively non-PSD covariance; no repair applied.')
    singular=smallest<=tolerance
    return dict(dimension=len(array),minimum_eigenvalue=smallest,maximum_eigenvalue=largest,
        psd_tolerance=tolerance,psd_passed=True,symmetry_max_error=symmetry_error,
        minimum_diagonal=float(np.min(np.diag(array))),negative_diagonals=int((np.diag(array)<0).sum()),
        condition_number=None if singular else largest/smallest,
        condition_status='singular_or_numerically_singular' if singular else 'finite',
        numerical_negative_eigenvalue=smallest<0,stabilization='none',units=UNITS)


def factor_covariance(factors,config=RISK_ESTIMATION_CONFIG):
    values=factors[list(FACTOR_COLUMNS)].to_numpy(dtype=float)
    valid=np.isfinite(values).all(axis=1); values=values[valid]
    n=len(values)
    if n<config.minimum_factor_observations or n<=config.covariance_ddof:
        raise RiskUnavailable(f'Insufficient valid FF3 factor observations: {n}.')
    matrix=np.cov(values,rowvar=False,ddof=config.covariance_ddof)
    return matrix,dict(factor_observations=n,**validate_covariance(matrix,config))


def fit_stock(stock_returns,factors,minimum=24):
    """Joint finite pairs, intercept, NumPy full-rank OLS; no zero-RF replacement."""
    if minimum<5:raise ValueError('At least five observations are required for positive residual degrees of freedom.')
    raw=np.asarray(stock_returns,dtype=float)
    values=factors[list(FACTOR_COLUMNS)].to_numpy(dtype=float)
    rf=factors.rf.to_numpy(dtype=float)
    if raw.ndim!=1 or len(raw)!=len(values):raise ValueError('Monthly return/factor alignment mismatch.')
    valid=np.isfinite(raw)&np.isfinite(rf)&np.isfinite(values).all(axis=1)
    n=int(valid.sum())
    months=[str(m) for m,ok in zip(factors.index,valid) if ok]
    record=dict(nobs=n,paired_months='|'.join(months),missing_stock_months=int((~np.isfinite(raw)).sum()),
        invalid_factor_rf_months=int((~(np.isfinite(rf)&np.isfinite(values).all(axis=1))).sum()),
        intercept=None,beta_mkt=None,beta_smb=None,beta_hml=None,r_squared=None,
        residual_sse=None,specific_variance=None,residual_df=None,design_rank=None,
        design_condition_number=None,specific_variance_status='unavailable',r_squared_status='unavailable')
    if n<minimum:return dict(record,status='insufficient_history')
    x=np.column_stack([np.ones(n),values[valid]]);y=raw[valid]-rf[valid]
    try:
        coefficients,_,rank,singular=np.linalg.lstsq(x,y,rcond=None)
        record['design_rank']=int(rank)
        if rank!=4:return dict(record,status='rank_deficient')
        residual=y-x@coefficients;sse=float(residual@residual);variance=sse/(n-4)
        centered=y-y.mean();sst=float(centered@centered)
        r2=None if sst==0 else 1-sse/sst
        condition=float(singular[0]/singular[-1])
        if not np.isfinite(coefficients).all() or not np.isfinite([sse,variance,condition]).all() or (r2 is not None and not np.isfinite(r2)):
            return dict(record,status='nonfinite_regression')
        if variance<0:return dict(record,status='negative_specific_variance')
        # Diagnostic threshold only. Never floor, replace or otherwise alter D.
        near_zero=np.finfo(float).eps*max(float(y@y/n),np.finfo(float).tiny)
        return dict(record,status='success',intercept=float(coefficients[0]),
            **dict(zip(BETA_COLUMNS,map(float,coefficients[1:]))),r_squared=r2,
            r_squared_status='constant_excess_return' if sst==0 else 'defined',
            residual_sse=sse,specific_variance=variance,residual_df=n-4,
            design_rank=int(rank),design_condition_number=condition,
            specific_variance_status='zero' if variance==0 else 'near_zero_retained' if variance<=near_zero else 'positive')
    except np.linalg.LinAlgError:return dict(record,status='linear_algebra_failure')


@dataclass
class DateEstimate:
    as_of: date
    exposures: pd.DataFrame
    factors: np.ndarray | None
    metadata: dict

    def snapshot(self,tickers=None,*,allow_unavailable=False,provenance=()):
        if self.metadata['status']!='success':raise RiskUnavailable(self.metadata['status'])
        requested=tuple(sorted(self.exposures.ticker)) if tickers is None else tuple(tickers)
        if not requested or len(set(requested))!=len(requested):raise ValueError('Request unique, nonempty tickers.')
        rows=self.exposures.set_index('ticker');unavailable=[];available=[]
        for ticker in requested:
            status=rows.loc[ticker,'status'] if ticker in rows.index else 'unknown_ticker'
            if status!='success':unavailable.append((ticker,str(status)))
            else:available.append(ticker)
        if unavailable and not allow_unavailable:raise UnavailableTickers(tuple(unavailable))
        if not available:raise UnavailableTickers(tuple(unavailable))
        chosen=rows.loc[available]
        return FF3RiskSnapshot(as_of=self.as_of,tickers=tuple(available),factor_names=FACTOR_NAMES,
            betas=tuple(tuple(map(float,row)) for row in chosen[list(BETA_COLUMNS)].to_numpy()),
            factor_covariance=tuple(tuple(map(float,row)) for row in self.factors),
            residual_variances=tuple(map(float,chosen.specific_variance)),return_unit=UNITS,
            window_start=self.metadata['window_start'],window_end=self.metadata['window_end'],
            latest_factor_month=self.metadata['latest_factor_month'],assumed_available_on=self.metadata['assumed_available_on'],
            availability_verified=False,observation_counts=tuple(map(int,chosen.nobs)),
            unavailable_tickers=tuple(unavailable),provenance=tuple(provenance))


def covariance_from_snapshot(snapshot,config=RISK_ESTIMATION_CONFIG):
    if snapshot.factor_names!=FACTOR_NAMES or snapshot.return_unit!=UNITS:
        raise ValueError('Factor ordering or covariance units mismatch.')
    b=np.asarray(snapshot.betas,dtype=float);f=np.asarray(snapshot.factor_covariance,dtype=float);d=np.asarray(snapshot.residual_variances,dtype=float)
    n=len(snapshot.tickers)
    if len(set(snapshot.tickers))!=n or b.shape!=(n,3) or f.shape!=(3,3) or d.shape!=(n,):raise ValueError('B/F/D ticker dimensions disagree.')
    if not np.isfinite(b).all() or not np.isfinite(d).all() or (d<0).any():raise RiskUnavailable('Invalid exposure or specific variance.')
    validate_covariance(f,config)
    covariance=b@f@b.T
    covariance[np.diag_indices(n)]+=d
    return covariance,validate_covariance(covariance,config)


class RollingFF3Estimator:
    def __init__(self,returns,factors,*,config=RISK_CONFIG,numerics=RISK_ESTIMATION_CONFIG):
        if config.lookback_months<config.minimum_observations or config.minimum_observations<5:
            raise ValueError('Require at least five paired observations inside the fixed calendar window.')
        self.config=config;self.numerics=numerics
        self.returns=monthly_frame(returns,('date','ticker','return_value'),ticker=True)
        self.factors=factor_frame(factors,config)
        self.panel=self.returns.pivot(index='month',columns='ticker',values='return_value')
        self.gaps=(self.returns.pivot(index='month',columns='ticker',values='interior_missing_sessions')
                   if 'interior_missing_sessions' in self.returns else self.panel*0)

    def fit_date(self,as_of):
        window=estimation_window(self.factors,as_of,self.config)
        factors=self.factors.reindex(window);prices=self.panel.reindex(window)
        metadata=dict(as_of=as_of,window_start=window[0].start_time.date(),window_end=window[-1].end_time.date(),
            latest_factor_month=window[-1].end_time.date(),
            assumed_available_on=assumed_available_on(window[-1],self.config.ff3_complete_intervening_months),
            availability_verified=False,publication_policy='one_complete_intervening_month_assumed_not_verified',
            calendar_month_slots=len(window),window_extended=False,alpha_purge_applied=False,
            latest_stock_observation_allowed=window[-1].end_time.date(),units=UNITS)
        if any(assumed_available_on(m,self.config.ff3_complete_intervening_months)>=as_of for m in window):
            raise RiskUnavailable('Window contains information beyond assumed decision cutoff.')
        if metadata['window_end']>=as_of:raise RiskUnavailable('Stock return observation is not completed before decision.')
        try:
            f,diagnostics=factor_covariance(factors,self.numerics);metadata.update(diagnostics,status='success')
        except RiskUnavailable as error:
            f=None;metadata.update(status='factor_covariance_unavailable',factor_error=str(error))
        records=[]; gaps=self.gaps.reindex(window)
        paired_factors=np.isfinite(factors[list(FACTOR_COLUMNS)+['rf']].to_numpy()).all(axis=1)
        for ticker in sorted(prices.columns):
            result=fit_stock(prices[ticker].to_numpy(),factors,self.config.minimum_observations)
            if f is None and result['status']=='success':result['status']='factor_covariance_unavailable'
            pair_valid=(np.isfinite(prices[ticker].to_numpy()) & paired_factors)
            result['included_months_with_interior_gaps']=int((gaps[ticker].gt(0).to_numpy() & pair_valid).sum())
            records.append({'decision_date':as_of,'ticker':ticker,**metadata,**result})
        return DateEstimate(as_of,pd.DataFrame(records),f,metadata)

    def estimate(self,returns=None,factors=None,*,as_of):
        """Protocol-compatible call; initialized frames can also be reused."""
        model=self if returns is None and factors is None else RollingFF3Estimator(returns,factors,config=self.config,numerics=self.numerics)
        return model.fit_date(as_of).snapshot(allow_unavailable=True)


def historical_rf(factors,config=RISK_CONFIG):
    frame=factor_frame(factors,config)
    return frame[['date','rf','assumed_available_on']].assign(availability_verified=False,units='monthly_decimal_return').reset_index(drop=True)


def latest_available_rf(factors,as_of,config=RISK_CONFIG):
    if type(as_of) is not date:raise ValueError('Use an explicit decision date.')
    frame=historical_rf(factors,config)
    available=frame[frame.assumed_available_on.map(lambda d:d<as_of)&np.isfinite(frame.rf)]
    if available.empty:raise RiskUnavailable('No finite assumed-available RF observation.')
    row=available.iloc[-1]
    return dict(observation_month=pd.Timestamp(row.date).date(),rf=float(row.rf),
        assumed_available_on=row.assumed_available_on,availability_verified=False,
        units='monthly_decimal_return',use='latest_historical_observation_not_a_future_realized_financing_rate')


def audit_information(estimate,model):
    """Independently check actual paired months and residuals, without refitting."""
    metadata=estimate.metadata;day=estimate.as_of
    window=pd.period_range(metadata['window_start'],metadata['window_end'],freq='M')
    if len(window)!=model.config.lookback_months:raise ValueError('Incorrect calendar-window length.')
    factors=model.factors.reindex(window);panel=model.panel.reindex(window)
    factor_values=factors[list(FACTOR_COLUMNS)+['rf']].to_numpy(dtype=float)
    factor_valid=np.isfinite(factor_values).all(axis=1)
    checked=0;latest=None
    labels=[str(m) for m in window]
    ends={str(m):m.end_time.date() for m in window}
    unsafe={str(m) for m in window if m.end_time.date()>=day or assumed_available_on(m,model.config.ff3_complete_intervening_months)>=day}
    for row in estimate.exposures.itertuples():
        valid=np.isfinite(panel[row.ticker].to_numpy(dtype=float))&factor_valid
        expected=[month for month,ok in zip(labels,valid) if ok]
        actual=row.paired_months.split('|') if row.paired_months else []
        if actual!=expected or row.nobs!=len(expected):raise ValueError('Persisted OLS paired months disagree with finite source pairs.')
        if unsafe.intersection(expected):raise ValueError('Regression includes future information.')
        if expected:
            own_latest=ends[expected[-1]]
            latest=max(latest,own_latest) if latest else own_latest
        if row.status=='success':
            if row.nobs<model.config.minimum_observations or row.residual_df!=row.nobs-4:raise ValueError('Invalid OLS observation count or residual df.')
            x=np.column_stack([np.ones(row.nobs),factor_values[valid,:3]])
            y=panel[row.ticker].to_numpy(dtype=float)[valid]-factor_values[valid,3]
            beta=np.array([row.intercept,row.beta_mkt,row.beta_smb,row.beta_hml])
            residual=y-x@beta;sse=float(residual@residual)
            if not np.isclose(sse,row.residual_sse,atol=1e-14,rtol=1e-10) or not np.isclose(sse/(row.nobs-4),row.specific_variance,atol=1e-14,rtol=1e-10):
                raise ValueError('Persisted residual variance differs from the same paired observations.')
        checked+=1
    return dict(paired_records_checked=checked,paired_month_audit_passed=True,
                residual_reconstruction_passed=True,latest_actually_paired_month=latest)
