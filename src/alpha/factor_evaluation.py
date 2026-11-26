"""Descriptive cross-sectional research; no lagging, execution or inference."""
import numpy as np
import pandas as pd

from ..config import CONFIG
from .alignment import align_features_targets


def evaluation_settings(config=CONFIG):
    for value in (config.ic_min_cross_section, config.ic_rolling_sessions,
                  config.ic_rolling_min_dates, config.factor_quantiles,
                  config.selection_min_ic_dates):
        if type(value) is not int or value < 2:
            raise ValueError("Research sample sizes, windows and group counts must be integers >= 2.")
    if type(config.selection_top_n) is not int or config.selection_top_n<1:
        raise ValueError("Selection top N must be a positive integer.")
    if config.factor_quantiles>10:
        raise ValueError("This research stage supports up to ten quantile groups.")
    if config.ic_rolling_min_dates > config.ic_rolling_sessions:
        raise ValueError("Rolling minimum exceeds its session window.")
    for value in (config.selection_min_factor_coverage, config.selection_min_ic_coverage,
                  config.factor_redundancy_threshold):
        if not 0 <= value <= 1:
            raise ValueError("Coverage and correlation thresholds must be in [0,1].")
    for value in (config.selection_min_abs_mean_ic, config.selection_min_abs_icir):
        if not np.isfinite(value) or value < 0:
            raise ValueError("Selection magnitude thresholds must be finite and nonnegative.")
    return {name:getattr(config,name) for name in (
        "ic_min_cross_section", "ic_rolling_sessions", "ic_rolling_min_dates", "factor_quantiles",
        "selection_min_ic_dates", "selection_min_factor_coverage", "selection_min_ic_coverage",
        "selection_min_abs_mean_ic", "selection_min_abs_icir", "selection_top_n",
        "factor_redundancy_threshold")}


def daily_ic(factor, target, minimum=8):
    """Rows are sessions, columns tickers. Rank only pairwise finite samples."""
    if type(minimum) is not int or minimum < 2:
        raise ValueError("IC requires at least two observations.")
    if not factor.index.equals(target.index) or not factor.columns.equals(target.columns):
        raise ValueError("IC inputs require identical session and ticker axes.")
    if "SPY" in factor.columns:
        raise ValueError("SPY is not an equity research peer.")
    x = factor.replace([np.inf,-np.inf],np.nan)
    y = target.replace([np.inf,-np.inf],np.nan)
    valid = x.notna() & y.notna()
    x,y = x.where(valid),y.where(valid)
    counts = valid.sum(axis=1)
    constant_x = x.max(axis=1).eq(x.min(axis=1)) & counts.gt(0)
    constant_y = y.max(axis=1).eq(y.min(axis=1)) & counts.gt(0)
    usable = counts.ge(minimum) & ~constant_x & ~constant_y
    pearson = x.corrwith(y,axis=1).clip(-1,1).where(usable)
    spearman = x.rank(axis=1,method="average").corrwith(
        y.rank(axis=1,method="average"),axis=1).clip(-1,1).where(usable)
    return pd.DataFrame({"n_pairs":counts,"pearson":pearson,"spearman":spearman,
                         "insufficient":counts.lt(minimum),"constant_factor":constant_x,
                         "constant_target":constant_y},index=factor.index)


def summarize_ic(values):
    """QCD convention: mean / sample std, no annualization or t statistic."""
    values = pd.Series(values,dtype=float).replace([np.inf,-np.inf],np.nan).dropna()
    count = len(values)
    mean,std = values.mean(),values.std(ddof=1)
    return dict(valid_ic_dates=count,mean_ic=mean,std_ic=std,
                icir=mean/std if pd.notna(std) and std>0 else np.nan,
                positive_ic_ratio=float(values.gt(0).mean()) if count else np.nan,
                abs_mean_ic=abs(mean),mean_abs_daily_ic=values.abs().mean(),
                direction="positive" if mean>0 else "negative" if mean<0 else "zero" if count else "unavailable")


def quantile_groups(factor, groups=10, minimum=8):
    """Value quantile edges, duplicate edges dropped; never split a tie."""
    if groups < 2 or minimum < 2:
        raise ValueError("Quantiles require at least two groups and observations.")
    if "SPY" in factor.columns:
        raise ValueError("SPY cannot enter equity quantile groups.")
    assignment = np.full(factor.shape,np.nan)
    populated = np.zeros(len(factor),dtype=int)
    for i,row in enumerate(factor.to_numpy(dtype=float)):
        valid = np.isfinite(row)
        if valid.sum() < max(groups,minimum) or len(np.unique(row[valid])) < 2:
            continue
        bins = np.asarray(pd.qcut(row[valid],q=groups,labels=False,duplicates="drop"),dtype=float)
        # Quantile edges can contain empty bins; report only actually populated groups.
        unique = np.unique(bins[np.isfinite(bins)])
        if len(unique) < 2:
            continue
        assignment[i,np.flatnonzero(valid)] = np.searchsorted(unique,bins)+1
        populated[i] = len(unique)
    return pd.DataFrame(assignment,index=factor.index,columns=factor.columns),populated


def quantile_returns(assignments, populated, returns, groups=10, minimum=8):
    if not assignments.index.equals(returns.index) or not assignments.columns.equals(returns.columns):
        raise ValueError("Quantile axes differ.")
    output=[]
    means = np.full((len(assignments),groups),np.nan)
    values = returns.replace([np.inf,-np.inf],np.nan).to_numpy()
    codes = assignments.to_numpy()
    sample_counts = (np.isfinite(codes) & np.isfinite(values)).sum(axis=1)
    for group in range(1,groups+1):
        members = codes==group
        valid = members & np.isfinite(values)
        count = valid.sum(axis=1)
        sums = np.where(valid,values,0).sum(axis=1)
        np.divide(sums,count,out=means[:,group-1],where=count>0)
        means[sample_counts<minimum,group-1]=np.nan
        output.append(pd.DataFrame({"date":assignments.index,"quantile":group,
            "member_count":members.sum(axis=1),"valid_return_count":count,
            "mean_return":means[:,group-1],"populated_groups":populated,
            "total_valid_returns":sample_counts}))
    top = np.full(len(assignments),np.nan)
    good = populated>=2
    top[good] = means[np.flatnonzero(good),populated[good]-1]
    spread = pd.DataFrame({"date":assignments.index,"populated_groups":populated,
                           "total_valid_returns":sample_counts,
                           "top_return":top,"bottom_return":means[:,0],
                           "raw_top_minus_bottom":top-means[:,0]})
    return pd.concat(output,ignore_index=True),spread


def evaluate_factors(features, targets, feature_ids, config=CONFIG):
    """Evaluate the supplied window descriptively. Selection must call its own cutoff API."""
    evaluation_settings(config)
    aligned = align_features_targets(features,targets,feature_ids)
    features,targets = aligned.features,aligned.targets
    if "SPY" in features.index.get_level_values("ticker"):
        raise ValueError("SPY must not enter equity factor evaluation.")
    daily, summaries, yearly, rolling, quantiles, spreads, profiles, spread_summaries = [],[],[],[],[],[],[],[]
    target_panels = {}
    for target_id,frame in targets.groupby(level="target_id",sort=True):
        horizon = frame["horizon_sessions"].unique()
        if len(horizon)!=1:
            raise ValueError("A target ID must identify exactly one horizon.")
        target_panels[target_id] = (int(horizon[0]), frame.droplevel("target_id")["return_value"].unstack("ticker"))
    for factor_id in aligned.feature_ids:
        factor = features[factor_id].unstack("ticker")
        factor = factor.replace([np.inf,-np.inf],np.nan)
        assignments,populated = quantile_groups(factor,config.factor_quantiles,config.ic_min_cross_section)
        finite = int(factor.notna().to_numpy().sum())
        for target_id,(horizon,target) in target_panels.items():
            target = target.reindex(index=factor.index,columns=factor.columns)
            identity = dict(factor_id=factor_id,target_id=target_id,horizon_sessions=horizon)
            ic = daily_ic(factor,target,config.ic_min_cross_section)
            for key,value in identity.items(): ic[key]=value
            daily.append(ic.rename_axis("date").reset_index())
            for method in ("pearson","spearman"):
                stats = summarize_ic(ic[method])
                summaries.append(dict(**identity,method=method,**stats,total_dates=len(ic),
                    ic_coverage=stats["valid_ic_dates"]/len(ic),feature_finite=finite,
                    feature_coverage=finite/factor.size,mean_pair_count=float(ic.n_pairs.mean()),
                    min_pair_count=int(ic.n_pairs.min()),max_pair_count=int(ic.n_pairs.max()),
                    pair_coverage=float(ic.n_pairs.sum()/factor.size),
                    insufficient_dates=int(ic.insufficient.sum()),
                    constant_factor_dates=int(ic.constant_factor.sum()),
                    constant_target_dates=int(ic.constant_target.sum()),
                    scope="descriptive_full_supplied_window"))
                years = pd.Index(ic.index).map(lambda day:day.year)
                for year,group in ic.groupby(years):
                    yearly.append(dict(**identity,method=method,year=int(year),**summarize_ic(group[method]),
                                       mean_pair_count=float(group.n_pairs.mean())))
                window = ic[method].rolling(config.ic_rolling_sessions,min_periods=config.ic_rolling_min_dates)
                mean,std = window.mean(),window.std(ddof=1)
                rolling.append(pd.DataFrame({"date":ic.index,**identity,"method":method,
                    "rolling_mean_ic":mean.to_numpy(),"rolling_std_ic":std.to_numpy(),
                    "rolling_icir":(mean/std.where(std>0)).to_numpy(),
                    "valid_dates_in_window":ic[method].rolling(config.ic_rolling_sessions,min_periods=1).count().to_numpy()}))
            q,spread = quantile_returns(assignments,populated,target,config.factor_quantiles,config.ic_min_cross_section)
            for key,value in identity.items(): q[key]=value; spread[key]=value
            quantiles.append(q); spreads.append(spread)
            for group,part in q.groupby("quantile"):
                profiles.append(dict(**identity,quantile=int(group),mean_return=part.mean_return.mean(),
                    valid_dates=int(part.mean_return.notna().sum()),
                    mean_member_count=float(part.member_count.mean()),
                    mean_valid_return_count=float(part.valid_return_count.mean())))
            values = spread.raw_top_minus_bottom
            spread_summaries.append(dict(**identity,mean_raw_spread=values.mean(),
                std_raw_spread=values.std(ddof=1),valid_dates=int(values.notna().sum()),
                positive_spread_ratio=values.dropna().gt(0).mean()))
    return {"daily_ic":pd.concat(daily,ignore_index=True),"summary":pd.DataFrame(summaries),
            "yearly_ic":pd.DataFrame(yearly),"rolling_ic":pd.concat(rolling,ignore_index=True),
            "quantile_returns":pd.concat(quantiles,ignore_index=True),
            "quantile_spreads":pd.concat(spreads,ignore_index=True),
            "quantile_profiles":pd.DataFrame(profiles),"spread_summary":pd.DataFrame(spread_summaries)}


def factor_correlations(features, minimum=8):
    """Mean daily pairwise Spearman correlation; equal weight to each valid date."""
    if "SPY" in features.index.get_level_values("ticker"):
        raise ValueError("SPY cannot enter equity factor correlations.")
    ids = list(features.columns)
    sums = np.zeros((len(ids),len(ids))); counts = np.zeros_like(sums,dtype=int)
    for _,frame in features.groupby(level="date",sort=True):
        values = frame.replace([np.inf,-np.inf],np.nan)
        corr = values.corr(method="spearman",min_periods=minimum).to_numpy()
        valid = np.isfinite(corr)
        sums += np.where(valid,corr,0); counts += valid
    means = np.full_like(sums,np.nan)
    np.divide(sums,counts,out=means,where=counts>0)
    return (pd.DataFrame(means,index=pd.Index(ids,name="factor_id"),columns=ids),
            pd.DataFrame(counts,index=pd.Index(ids,name="factor_id"),columns=ids))
