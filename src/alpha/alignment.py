"""Explicit feature allowlists with label values and availability kept separate."""
from dataclasses import dataclass

import pandas as pd

from .preprocessing import validate_feature_ids


@dataclass
class AlignedResearchData:
    feature_ids: tuple[str, ...]
    features: pd.DataFrame
    targets: pd.DataFrame


def align_features_targets(features: pd.DataFrame, targets: pd.DataFrame, feature_ids) -> AlignedResearchData:
    """Align a wide prepared matrix and a long target table by date/ticker keys."""
    ordered = validate_feature_ids(feature_ids)
    if features.index.names != ["date", "ticker"] or not features.index.is_unique:
        raise ValueError("Feature keys must be unique (date,ticker).")
    if not features.columns.is_unique or not set(ordered) <= set(features.columns):
        raise ValueError("Feature matrix is missing requested allowlisted columns.")
    if not targets.index.names == ["date", "ticker", "target_id"]:
        raise ValueError("Target index must be (date,ticker,target_id).")
    if not targets.index.is_unique:
        raise ValueError("Target keys must be unique.")
    if not targets.index.droplevel("target_id").unique().sort_values().equals(features.index.sort_values()):
        raise ValueError("Target anchor keys differ from feature keys.")
    if targets["horizon_sessions"].isna().any():
        raise ValueError("Every target row needs an explicit horizon.")
    # Do not use a dropna join or add label metadata to the feature columns.
    return AlignedResearchData(ordered, features.loc[:,list(ordered)].sort_index(), targets.sort_index())
