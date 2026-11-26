"""Small exact cross-module alignment checks; never repair incompatible inputs."""
import numpy as np
import pandas as pd


class IntegrationUnavailable(ValueError):
    pass


def require(condition,message):
    if not condition:raise IntegrationUnavailable(message+' No automatic recomputation was started.')


def require_file(path,stage):
    from ..paths import owned_output_path
    require(owned_output_path(path).is_file(),f'{stage}: missing {path}. Full local mode requires retained datasets/artifacts; use --demo for public synthetic mode or restore the verified local files.')


def prediction_alignment(predictions,dates,tickers,previous):
    require(set(dates).issubset(set(predictions.date)),'Alpha/Risk decision-date mismatch.')
    own=predictions[predictions.date.isin(dates)&predictions.prediction.notna()]
    require(own.units.eq('decimal_price_return').all(),'Alpha prediction units differ from expected decimal_price_return.')
    require(set(own.ticker).issubset(tickers) and not own.ticker.eq('SPY').any(),'Prediction ticker universe differs from constituent universe.')
    require(not own.duplicated(['date','ticker']).any(),'Duplicate Alpha decision/ticker keys.')
    require(own.available_on.notna().all() and all(a<=d for a,d in zip(own.available_on,own.date)),'Prediction information not available by decision.')
    require(all(f==previous[d] for f,d in zip(own.feature_observed_through,own.date)),'Features do not use the exact prior exchange session.')
    for field in ('train_label_end','validation_label_end'):
        if field in own:
            known=own[own[field].notna()]
            require(all(a<d for a,d in zip(known[field],known.date)),field+' reaches decision/future information.')
    return own


def schedule_alignment(schedule,sessions,dates):
    require(list(schedule.signal_date)==list(dates),'Portfolio/Backtesting signal dates differ.')
    for row in schedule.itertuples():
        next_session=next((s for s in sessions if s>row.signal_date),None)
        require(row.scheduled_execution==next_session,'Execution is not the exact next exchange session.')


def result_alignment(daily,spy,performance_row):
    require(list(daily.date)==list(spy.date),'Backtesting/SPY valuation dates differ; no inner date dropping.')
    np.testing.assert_allclose(daily.daily_return.iloc[1:],daily.nav.pct_change().iloc[1:],atol=1e-12,rtol=1e-10)
    np.testing.assert_allclose(daily.nav.iloc[-1],performance_row.final_nav,atol=1e-7,rtol=1e-12)
    require(int(performance_row.valid_daily_return_count)==len(daily)-1,'Evaluation included initial anchor or changed sample.')
