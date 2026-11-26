"""Chronological session windows, QCD models and train-fitted missing policies."""
from dataclasses import asdict, dataclass
from math import ceil

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from ..config import CONFIG
from .factor_selection import select_training_factors

MODELS=("ols","ridge","lasso","elasticnet","random_forest","xgboost")
STREAMS=(*MODELS,"equal_weight")


def ml_settings(config=CONFIG):
    names=[name for name in asdict(config) if name.startswith("ml_")]
    result={name:getattr(config,name) for name in names}
    for name in ("ml_training_sessions","ml_validation_sessions","ml_min_train_rows","ml_jobs",
                 "ml_rf_trees","ml_xgb_trees","ml_max_iter","ml_rf_depth","ml_rf_min_leaf","ml_xgb_depth"):
        if type(result[name]) is not int or result[name]<1: raise ValueError(f"Invalid {name}.")
    if type(config.ml_purge_sessions) is not int or config.ml_purge_sessions<0:
        raise ValueError("Purge must be a nonnegative session count.")
    if config.ml_training_sessions<=config.ml_validation_sessions+config.ml_purge_sessions:
        raise ValueError("Insufficient window for internal training, purge and validation.")
    if not 0<config.ml_min_feature_fraction<=1: raise ValueError("Invalid minimum feature fraction.")
    if config.feature_lag_sessions!=1: raise ValueError("Use existing one-session prepared features.")
    if config.ml_redundancy_policy!="training_exact_equal_alpha3_alpha6": raise ValueError("Unknown redundancy policy.")
    if config.ml_prediction_policy!="month_last_session_before_close": raise ValueError("Unknown decision policy.")
    return result


@dataclass(frozen=True)
class TrainingWindow:
    prediction_date: object
    outer_dates: tuple
    fit_dates: tuple
    validation_dates: tuple
    outer_purged_dates: tuple
    inner_purged_dates: tuple


def training_window(sessions, prediction_date, config=CONFIG):
    ml_settings(config)
    if tuple(sorted(set(sessions)))!=tuple(sessions) or prediction_date not in sessions:
        raise ValueError("Use unique chronological exchange-session dates.")
    position=sessions.index(prediction_date)
    stop=position-config.ml_purge_sessions
    if stop<config.ml_training_sessions: return None
    outer=tuple(sessions[stop-config.ml_training_sessions:stop])
    boundary=len(outer)-config.ml_validation_sessions
    fit_stop=boundary-config.ml_purge_sessions
    return TrainingWindow(prediction_date,outer,outer[:fit_stop],outer[boundary:],
        tuple(sessions[stop:position]),outer[fit_stop:boundary])


def available_labels(targets,dates,cutoff):
    """Only requested anchors with finite labels released strictly before cutoff."""
    part=targets.loc[targets.index.get_level_values("date").isin(dates)].copy()
    allowed=part.available_on.notna() & part.available_on.lt(cutoff) & part.end_date.notna()
    allowed &= part.end_date.lt(cutoff)
    part["return_value"]=part.return_value.where(allowed).replace([np.inf,-np.inf],np.nan)
    finite=part.return_value.notna()
    if (part.loc[finite,"available_on"]<part.loc[finite,"end_date"]).any():
        raise ValueError("Labels cannot precede their endpoint close.")
    return part


def select_window_features(features,targets,feature_ids,window,target_id,config=CONFIG):
    # Detect equivalence on internal fit observations only, never on validation or OOS.
    candidates=list(feature_ids)
    a="worldquant_style.alpha_3.causal.v2"; b="worldquant_style.alpha_6.causal.v1"
    redundant=None
    if a in candidates and b in candidates:
        train=features.loc[features.index.get_level_values("date").isin(window.fit_dates),[a,b]]
        if train[a].notna().any() and train[a].equals(train[b].rename(a)):
            candidates.remove(b); redundant=b
    # Every fold calls the existing cutoff-aware Task 5D API.
    selected=select_training_factors(features,targets,candidates,training_dates=window.fit_dates,
        availability_cutoff=window.validation_dates[0],target_id=target_id,config=config,ranking="abs_icir_legacy")
    if redundant:
        selected.decisions=pd.concat([selected.decisions,pd.DataFrame([dict(factor_id=redundant,
            version="1",target_id=target_id,selected=False,passes_criteria=False,
            exclusion_reasons="training_exact_equivalence_alpha3",direction_multiplier=0)])],ignore_index=True)
    return selected


def make_model(name,config=CONFIG):
    if name=="ols": return LinearRegression()
    if name=="ridge": return Ridge(alpha=config.ml_ridge_alpha)
    if name=="lasso": return Lasso(alpha=config.ml_lasso_alpha,max_iter=config.ml_max_iter,random_state=config.ml_seed)
    if name=="elasticnet": return ElasticNet(alpha=config.ml_elasticnet_alpha,l1_ratio=config.ml_elasticnet_l1_ratio,
                                             max_iter=config.ml_max_iter,random_state=config.ml_seed)
    if name=="random_forest": return RandomForestRegressor(n_estimators=config.ml_rf_trees,
        max_depth=config.ml_rf_depth,min_samples_leaf=config.ml_rf_min_leaf,
        random_state=config.ml_seed,n_jobs=config.ml_jobs)
    if name=="xgboost": return XGBRegressor(n_estimators=config.ml_xgb_trees,learning_rate=config.ml_xgb_learning_rate,
        max_depth=config.ml_xgb_depth,subsample=config.ml_xgb_subsample,colsample_bytree=config.ml_xgb_colsample,
        objective="reg:squarederror",tree_method="hist",random_state=config.ml_seed,n_jobs=config.ml_jobs)
    raise ValueError("Unknown QCD model.")


@dataclass
class FittedModel:
    model: object
    features: tuple[str,...]
    medians: pd.Series | None
    minimum_features: int
    metadata: dict

    def predict(self,features):
        x=features.loc[:,list(self.features)].replace([np.inf,-np.inf],np.nan)
        allowed=x.notna().sum(axis=1).ge(self.minimum_features)
        result=pd.Series(np.nan,index=x.index,dtype=float)
        if allowed.any():
            values=x.loc[allowed]
            if self.medians is not None: values=values.fillna(self.medians)
            result.loc[allowed]=self.model.predict(values.to_numpy())
        return result


def fit_model(name,features,labels,feature_ids,config=CONFIG):
    """Explicit selected columns only; no learned scaling beyond saved preparation."""
    ids=tuple(feature_ids)
    if not ids: raise ValueError("No selected features.")
    x=features.loc[:,list(ids)].replace([np.inf,-np.inf],np.nan)
    y=labels.reindex(x.index).replace([np.inf,-np.inf],np.nan)
    minimum=max(1,ceil(config.ml_min_feature_fraction*len(ids)))
    retained=y.notna() & x.notna().sum(axis=1).ge(minimum)
    x,y=x.loc[retained],y.loc[retained]
    if len(y)<config.ml_min_train_rows: raise ValueError("insufficient_train_rows")
    medians=None if name=="xgboost" else x.median(axis=0)
    if medians is not None and medians.isna().any(): raise ValueError("all_missing_selected_feature")
    model=make_model(name,config)
    model.fit((x if medians is None else x.fillna(medians)).to_numpy(),y.to_numpy())
    metadata=dict(model_id=name,model_version="qcd_integrated_v1",parameters=model.get_params(),
        features=list(ids),minimum_features=minimum,fit_rows=len(y),excluded_rows=int(len(retained)-retained.sum()),
        input_rows=len(retained),missing_policy="native_nan" if medians is None else "training_median",
        medians=None if medians is None else medians.to_dict(),
        fit_start=str(x.index.get_level_values("date").min()),fit_end=str(x.index.get_level_values("date").max()))
    if hasattr(model,"coef_"): metadata["coefficients"]=model.coef_.tolist()
    if hasattr(model,"feature_importances_"): metadata["feature_importances"]=model.feature_importances_.tolist()
    return FittedModel(model,ids,medians,minimum,metadata)


def composite(features,ids,directions,config=CONFIG):
    if not ids: return pd.Series(np.nan,index=features.index,dtype=float)
    x=features.loc[:,list(ids)].replace([np.inf,-np.inf],np.nan)
    minimum=max(1,ceil(config.ml_min_feature_fraction*len(ids)))
    return x.mul(pd.Series(directions)).mean(axis=1).where(x.notna().sum(axis=1).ge(minimum))
