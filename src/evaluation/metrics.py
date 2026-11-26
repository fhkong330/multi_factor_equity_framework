"""Daily performance mathematics; explicit undefined values, strict alignment."""
from calendar import monthrange
from datetime import date
import numpy as np
import pandas as pd
from .config import EVALUATION_CONFIG as C


def equivalent_rf(monthly, dates, calendar):
    dates=pd.DatetimeIndex(pd.to_datetime(dates))
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError('Evaluation dates must be unique and sorted.')
    source=monthly.copy();source['month']=pd.to_datetime(source.date).dt.to_period('M')
    if source.month.duplicated().any() or source.rf.isna().any() or not np.isfinite(source.rf).all() or (source.rf<=-1).any():
        raise ValueError('Invalid monthly RF observations.')
    by_month=source.set_index('month').rf;rows=[];checks=[]
    for month in dates.to_period('M').unique():
        if month not in by_month.index:raise ValueError('Missing monthly RF: '+str(month))
        full=calendar.sessions(date(month.year,month.month,1),date(month.year,month.month,monthrange(month.year,month.month)[1]))
        if not full:raise ValueError('Empty full-month exchange calendar.')
        rate=float(by_month[month]);daily=float(np.expm1(np.log1p(rate)/len(full)))
        own=dates[dates.to_period('M')==month]
        if not set(own.date).issubset(full):raise ValueError('Off-calendar evaluation session.')
        reconstructed=float(np.expm1(np.log1p(daily)*len(full)))
        np.testing.assert_allclose(reconstructed,rate,atol=1e-14,rtol=1e-12)
        checks.append(dict(economic_month=str(month),monthly_rf=rate,full_month_session_count=len(full),evaluation_sessions=len(own),full_month_reconstructed_rf=reconstructed,reconstruction_error=reconstructed-rate,partial_evaluation_month=len(own)!=len(full)))
        for day in own:
            rows.append(dict(date=day.date(),economic_month=str(month),monthly_rf=rate,full_month_session_count=len(full),equivalent_daily_rf=daily,units='daily_decimal_return',observed_daily_rate=False,use='ex_post_evaluation_only_not_cash_or_decisions',source_available_on=None))
    return pd.DataFrame(rows),pd.DataFrame(checks)


def drawdowns(nav, dates):
    values=np.asarray(nav,dtype=float);dates=pd.DatetimeIndex(pd.to_datetime(dates))
    if len(values)!=len(dates) or not len(values) or not np.isfinite(values).all() or (values<=0).any():raise ValueError('Finite positive aligned NAV required.')
    peaks=np.maximum.accumulate(values);dd=values/peaks-1
    trough=int(np.argmin(dd));minimum=float(dd[trough])
    if minimum==0:
        return dd,dict(maximum_drawdown=0.,peak_date=None,trough_date=None,recovery_date=None,recovered=None,peak_to_trough_sessions=None,drawdown_duration_sessions=0,drawdown_duration_calendar_days=0,duration_end_date=None,drawdown_status='no_drawdown')
    peak=int(np.flatnonzero(values[:trough+1]==peaks[trough])[-1])
    recovered=np.flatnonzero(values[trough+1:]>=values[peak])
    recovery=int(trough+1+recovered[0]) if len(recovered) else None
    end=recovery if recovery is not None else len(values)-1
    return dd,dict(maximum_drawdown=minimum,peak_date=dates[peak].date(),trough_date=dates[trough].date(),recovery_date=None if recovery is None else dates[recovery].date(),recovered=recovery is not None,peak_to_trough_sessions=trough-peak,drawdown_duration_sessions=end-peak,drawdown_duration_calendar_days=(dates[end]-dates[peak]).days,duration_end_date=dates[end].date(),drawdown_status='recovered' if recovery is not None else 'unrecovered')


def safe_ratio(numerator, denominator):
    return float(numerator/denominator) if np.isfinite(numerator) and np.isfinite(denominator) and abs(denominator)>C.denominator_atol else np.nan


def evaluate(nav, dates, returns, rf, benchmark):
    nav=np.asarray(nav,dtype=float);r=np.asarray(returns,dtype=float);rf=np.asarray(rf,dtype=float);b=np.asarray(benchmark,dtype=float)
    if len(nav)!=len(r)+1 or len(dates)!=len(nav) or len(rf)!=len(r) or len(b)!=len(r):raise ValueError('Exact aligned inputs required; no inner date dropping.')
    labels=pd.DatetimeIndex(pd.to_datetime(dates))
    if labels.has_duplicates or not labels.is_monotonic_increasing:raise ValueError('Unique ordered valuation dates required.')
    if not len(r) or not np.isfinite(np.r_[nav,r,rf,b]).all() or (nav<=0).any() or (r<=-1).any():raise ValueError('Missing/nonfinite or invalid performance inputs.')
    expected=nav[1:]/nav[:-1]-1
    np.testing.assert_allclose(r,expected,atol=1e-12,rtol=1e-10)
    cumulative=float(nav[-1]/nav[0]-1);compound=float(np.expm1(np.log1p(r).sum()))
    np.testing.assert_allclose(compound,cumulative,atol=1e-12,rtol=1e-10)
    annual=float(np.expm1(np.log(nav[-1]/nav[0])*C.sessions_per_year/len(r)))
    std=lambda x:float(np.std(x,ddof=C.ddof)) if len(x)>C.ddof else np.nan
    excess=r-rf;active=r-b;sd=std(r);esd=std(excess);asd=std(active)
    dd,detail=drawdowns(nav,dates)
    metrics=dict(initial_nav=float(nav[0]),final_nav=float(nav[-1]),total_dollar_pnl=float(nav[-1]-nav[0]),cumulative_return=cumulative,annualized_return=annual,mean_daily_return=float(r.mean()),daily_return_std=sd,annualized_volatility=sd*np.sqrt(C.sessions_per_year),sharpe=safe_ratio(float(excess.mean()),esd)*np.sqrt(C.sessions_per_year),tracking_error=asd*np.sqrt(C.sessions_per_year),information_ratio=safe_ratio(float(active.mean()),asd)*np.sqrt(C.sessions_per_year),calmar=safe_ratio(annual,abs(detail['maximum_drawdown'])),valid_daily_return_count=len(r),valuation_observations=len(nav),cumulative_reconciliation_error=compound-cumulative,**detail)
    return metrics,dd


def period_returns(frame, calendar, frequency):
    """Compounded evaluation returns, with full-calendar session coverage labels."""
    dates=pd.to_datetime(frame.date);records=[]
    for period,group in frame.groupby(dates.dt.to_period(frequency),sort=True):
        start=period.start_time.date();end=period.end_time.date()
        full=calendar.sessions(start,end);own=tuple(pd.to_datetime(group.date).dt.date)
        records.append(dict(period=str(period),start_date=own[0],end_date=own[-1],return_observations=len(group),full_period_sessions=len(full),partial_period=own!=full,compounded_return=float(np.expm1(np.log1p(group.portfolio_return).sum()))))
    return pd.DataFrame(records)
