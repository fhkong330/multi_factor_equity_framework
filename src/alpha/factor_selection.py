"""Horizon-specific training selection with strict label-availability cutoffs."""
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from ..config import CONFIG
from .alignment import align_features_targets
from .factor_evaluation import daily_ic, summarize_ic, evaluation_settings
from .library.registry import REGISTRY


@dataclass
class FactorSelectionResult:
    decisions: pd.DataFrame
    selected_ids: tuple[str,...]
    metadata: dict


def select_training_factors(features, targets, feature_ids, *, training_dates,
                            availability_cutoff: date, target_id: str, config=CONFIG,
                            ranking="abs_mean_ic"):
    """Use only explicit training anchors and labels with available_on < cutoff.

    Date-only labels are released after close, so cutoff equality is excluded.
    Never accepts an externally supplied full-sample IC summary.
    """
    evaluation_settings(config)
    if ranking not in {"abs_mean_ic", "abs_icir_legacy"}:
        raise ValueError("Unknown causal factor ranking.")
    if type(availability_cutoff) is not date:
        raise ValueError("Cutoff must be a calendar date, with strict-before availability.")
    dates = tuple(training_dates)
    if not dates or len(set(dates))!=len(dates) or any(type(day) is not date or day>=availability_cutoff for day in dates):
        raise ValueError("Unique explicit training dates must precede the cutoff.")
    aligned = align_features_targets(features,targets,feature_ids)
    if "SPY" in features.index.get_level_values("ticker"):
        raise ValueError("SPY cannot be selected as an equity factor peer.")
    if not set(dates)<=set(features.index.get_level_values("date")):
        raise ValueError("Training dates are absent from the feature grid.")
    if target_id not in targets.index.get_level_values("target_id"):
        raise ValueError("Unknown selection target.")
    labels = aligned.targets.xs(target_id,level="target_id")
    if labels.horizon_sessions.nunique()!=1:
        raise ValueError("Selection must be horizon-specific.")
    missing_dates = set(dates)-set(labels.index.get_level_values("date"))
    if missing_dates:
        raise ValueError("Training target anchor dates missing.")
    # Remove non-training rows BEFORE inspecting any label values or availability.
    labels = labels.loc[labels.index.get_level_values("date").isin(dates)]
    available = labels.available_on.notna() & labels.available_on.lt(availability_cutoff)
    valid_label = labels.return_value.notna()
    if ((labels.available_on < labels.end_date).fillna(False) & valid_label).any():
        raise ValueError("Target availability cannot precede its endpoint close.")
    eligible_labels = labels.return_value.where(available).unstack("ticker")
    train_features = aligned.features.loc[aligned.features.index.get_level_values("date").isin(dates)]
    decisions=[]
    for factor_id in aligned.feature_ids:
        factor = train_features[factor_id].unstack("ticker").replace([np.inf,-np.inf],np.nan)
        label = eligible_labels.reindex(index=factor.index,columns=factor.columns)
        ic = daily_ic(factor,label,config.ic_min_cross_section)
        stats = summarize_ic(ic.spearman)
        coverage = float(factor.notna().to_numpy().sum()/factor.size)
        ic_coverage = stats["valid_ic_dates"]/len(dates)
        reasons=[]
        if coverage<config.selection_min_factor_coverage: reasons.append("factor_coverage")
        if stats["valid_ic_dates"]<config.selection_min_ic_dates: reasons.append("valid_ic_dates")
        if ic_coverage<config.selection_min_ic_coverage: reasons.append("ic_coverage")
        if not np.isfinite(stats["mean_ic"]) or abs(stats["mean_ic"])<=config.selection_min_abs_mean_ic:
            reasons.append("mean_ic")
        if not np.isfinite(stats["icir"]) or abs(stats["icir"])<=config.selection_min_abs_icir:
            reasons.append("icir")
        spec = REGISTRY.get(factor_id)
        decisions.append(dict(factor_id=factor_id,version=spec.version,target_id=target_id,
            horizon_sessions=int(labels.horizon_sessions.iloc[0]),**stats,
            factor_coverage=coverage,ic_coverage=ic_coverage,abs_icir=abs(stats["icir"]),
            passes_criteria=not reasons,selected=False,exclusion_reasons=";".join(reasons),
            direction_multiplier=1 if stats["mean_ic"]>0 else -1 if stats["mean_ic"]<0 else 0))
    result = pd.DataFrame(decisions)
    order = (["abs_mean_ic","abs_icir","factor_coverage","factor_id"] if ranking=="abs_mean_ic"
             else ["abs_icir","abs_mean_ic","factor_id"])
    candidates = result[result.passes_criteria].sort_values(
        order,ascending=[False]*(len(order)-1)+[True],kind="stable")
    chosen = candidates.head(config.selection_top_n).index
    result.loc[chosen,"selected"]=True
    result.loc[result.passes_criteria & ~result.selected,"exclusion_reasons"]="top_n_limit"
    selected = tuple(result.loc[chosen,"factor_id"])
    usable = available & valid_label
    metadata = dict(scope="training_only",target_id=target_id,cutoff=availability_cutoff.isoformat(),
        label_availability_rule="available_on < cutoff (after endpoint close)",
        training_dates=[day.isoformat() for day in sorted(dates)],
        usable_labels=int(usable.sum()),excluded_unavailable_labels=int((valid_label & ~available).sum()),
        max_label_available_on=str(labels.loc[usable,"available_on"].max()) if usable.any() else None,
        method="spearman",ranking=", ".join(order),selected_ids=list(selected))
    return FactorSelectionResult(result,selected,metadata)
