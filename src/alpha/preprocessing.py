"""Source-close masks, per-date QCD normalization and the shared session lag."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from ..config import CONFIG, ResearchConfig
from ..contracts import FactorRow, PreparedFactorRow
from .inputs import FactorInputs
from .library.panel import MarketPanel
from .library.registry import REGISTRY
# Canonical raw-factor fields; independent of any production factor collection.
RAW_SCHEMA = pa.schema([
    pa.field("date", pa.date32(), nullable=False),
    pa.field("ticker", pa.string(), nullable=False),
    pa.field("factor_id", pa.string(), nullable=False),
    pa.field("value", pa.float64()),
    pa.field("observed_through", pa.date32()),
    pa.field("available_on", pa.date32()),
])

PREPARED_SCHEMA = pa.schema([
    *RAW_SCHEMA,
    pa.field("source_date", pa.date32()),
    pa.field("source_available_on", pa.date32()),
])


def preprocessing_settings(config: ResearchConfig) -> dict:
    if not 0 <= config.factor_winsor_lower < config.factor_winsor_upper <= 1:
        raise ValueError("Winsor quantiles must satisfy 0 <= lower < upper <= 1.")
    if type(config.factor_zscore_ddof) is not int or config.factor_zscore_ddof not in (0, 1):
        raise ValueError("Z-score ddof must be zero or one.")
    if type(config.factor_min_cross_section) is not int or config.factor_min_cross_section < 2:
        raise ValueError("Minimum cross-section must be at least two.")
    if type(config.feature_lag_sessions) is not int or config.feature_lag_sessions != 1:
        raise ValueError("The shared feature lag must be exactly one exchange session.")
    return dict(winsor_lower=config.factor_winsor_lower, winsor_upper=config.factor_winsor_upper,
                zscore_ddof=config.factor_zscore_ddof, minimum_cross_section=config.factor_min_cross_section,
                quantile_interpolation="linear", feature_lag_sessions=1,
                normalization_cutoff="source_session_after_close",
                decision_availability="next_exchange_session_before_close")


def validate_feature_ids(feature_ids):
    ids = tuple(feature_ids)
    allowed = {spec.factor_id for spec in REGISTRY.select()}
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= allowed:
        raise ValueError("Feature IDs must be a unique ordered allowlist of registered causal factors.")
    return ids


@dataclass
class PreparedFactorResult:
    table: pa.Table
    summary: dict
    daily: list[dict]


class CrossSectionalFactorPreprocessor:
    def __init__(self, inputs: FactorInputs, feature_ids, config: ResearchConfig = CONFIG):
        self.inputs = inputs
        self.factor_ids = validate_feature_ids(feature_ids)
        self.config = config
        self.settings = preprocessing_settings(config)
        self.panel = MarketPanel(inputs)
        self.population = self.panel.eligible
        self.row_index = pd.MultiIndex.from_product([inputs.sessions, inputs.tickers], names=["date", "ticker"])
        self.dates = pa.array(np.repeat(np.array(inputs.sessions, dtype="datetime64[D]"), len(inputs.tickers)), type=pa.date32())
        self.tickers = pa.array(np.tile(inputs.tickers, len(inputs.sessions)))
        previous = (None, *inputs.sessions[:-1])
        self.source_dates = pa.array([day for day in previous for _ in inputs.tickers], type=pa.date32())

    def prepare_table(self, raw: pa.Table) -> PreparedFactorResult:
        """Prepare one complete factor group with proof of raw, unlagged dates."""
        if raw.schema != RAW_SCHEMA or not raw.num_rows:
            raise ValueError("Expected a nonempty raw FactorRow table; prepared data cannot be lagged again.")
        identities = pc.unique(raw["factor_id"]).to_pylist()
        if len(identities) != 1 or identities[0] not in self.factor_ids:
            raise ValueError("Expected one causal production factor from the feature allowlist.")
        factor_id = identities[0]
        finite = pc.is_valid(raw["value"])
        for field in ("observed_through", "available_on"):
            if not pc.all(pc.equal(pc.is_valid(raw[field]), finite)).as_py():
                raise ValueError("Raw availability masks differ from raw value masks.")
            if not pc.all(pc.fill_null(pc.equal(raw[field], raw["date"]), True)).as_py():
                raise ValueError("Raw factor dates must be unlagged; input appears already prepared.")
        if not pc.all(pc.fill_null(pc.is_finite(raw["value"]), True)).as_py():
            raise ValueError("Raw factors must contain finite values or null.")
        frame = raw.select(["date", "ticker", "value"]).to_pandas(date_as_object=True)
        if frame.duplicated(["date", "ticker"]).any():
            raise ValueError("Duplicate raw factor keys.")
        series = frame.set_index(["date", "ticker"])["value"]
        if len(series) != len(self.row_index) or not series.index.isin(self.row_index).all():
            raise ValueError("Raw factor grid differs from the supplied exchange sessions and universe.")
        values = series.reindex(self.row_index).unstack("ticker").reindex(columns=self.inputs.tickers)
        observed = values.notna()
        masked = values.where(self.population)
        counts = masked.count(axis=1)
        low = masked.quantile(self.config.factor_winsor_lower, axis=1, interpolation="linear")
        high = masked.quantile(self.config.factor_winsor_upper, axis=1, interpolation="linear")
        clipped = masked.clip(lower=low, upper=high, axis=0)
        mean = clipped.mean(axis=1)
        std = clipped.std(axis=1, ddof=self.config.factor_zscore_ddof)
        insufficient = counts < self.config.factor_min_cross_section
        constant = clipped.max(axis=1).eq(clipped.min(axis=1)) & counts.gt(0)
        usable = ~insufficient & ~constant & std.notna() & std.gt(0)
        normalized = clipped.sub(mean, axis=0).div(std, axis=0).where(usable, axis=0)
        normalized = normalized.replace([np.inf, -np.inf], np.nan)
        prepared = normalized.shift(1)
        array = pa.array(prepared.to_numpy().ravel(), type=pa.float64(), from_pandas=True)
        valid = pc.is_valid(array)
        metadata = pc.if_else(valid, self.source_dates, pa.scalar(None, pa.date32()))
        available = pc.if_else(valid, self.dates, pa.scalar(None, pa.date32()))
        source_valid = pa.array(observed.shift(1, fill_value=False).to_numpy().ravel())
        source_availability = pc.if_else(source_valid, self.source_dates, pa.scalar(None, pa.date32()))
        table = pa.Table.from_arrays([
            self.dates, self.tickers, pa.repeat(pa.scalar(factor_id), len(array)), array,
            metadata, available, self.source_dates, source_availability,
        ], schema=PREPARED_SCHEMA)
        normalized_counts = normalized.count(axis=1)
        prepared_counts = prepared.count(axis=1)
        winsorized = ((masked.lt(low, axis=0) | masked.gt(high, axis=0)) & masked.notna()).sum(axis=1)
        summary = dict(
            factor_id=factor_id, rows=len(array), raw_finite=int(observed.to_numpy().sum()),
            raw_missing=int(values.isna().to_numpy().sum()),
            source_population_excluded=int((observed & ~self.population).to_numpy().sum()),
            winsorized_values=int(winsorized.sum()), insufficient_dates=int(insufficient.sum()),
            constant_dates=int(constant.sum()), normalized_finite=int(normalized_counts.sum()),
            prepared_finite=int(prepared_counts.sum()), prepared_missing=int(prepared.isna().to_numpy().sum()),
            last_source_session_without_next_session=int(normalized_counts.iloc[-1]),
        )
        daily = [dict(factor_id=factor_id, source_date=day, source_finite=int(observed.loc[day].sum()),
                      eligible_finite=int(counts.loc[day]), normalized_finite=int(normalized_counts.loc[day]),
                      prepared_finite=int(prepared_counts.loc[day]), winsorized_values=int(winsorized.loc[day]),
                      insufficient=bool(insufficient.loc[day]), constant=bool(constant.loc[day]))
                 for day in self.inputs.sessions]
        return PreparedFactorResult(table, summary, daily)

    def prepare(self, raw_factors: list[FactorRow]) -> list[PreparedFactorRow]:
        groups = {}
        for row in raw_factors:
            groups.setdefault(row["factor_id"], []).append(row)
        result = []
        for records in groups.values():
            # Do not silently discard extra prepared columns via Arrow projection.
            if any(set(row) != set(RAW_SCHEMA.names) for row in records):
                raise ValueError("Expected raw FactorRow fields only.")
            result.extend(self.prepare_table(pa.Table.from_pylist(records, schema=RAW_SCHEMA)).table.to_pylist())
        return sorted(result, key=lambda row: (row["date"], row["ticker"], row["factor_id"]))
