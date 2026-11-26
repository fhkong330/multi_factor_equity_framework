"""Exact-session, close-anchored forward price returns."""
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from ..config import CONFIG, ResearchConfig
from ..data.processing import SPLIT_ADJUSTED
from .inputs import FactorInputs
from .library.panel import MarketPanel

TARGET_SCHEMA = pa.schema([
    pa.field("date", pa.date32(), nullable=False),
    pa.field("ticker", pa.string(), nullable=False),
    pa.field("end_date", pa.date32()),
    pa.field("return_value", pa.float64()),
    pa.field("target_id", pa.string(), nullable=False),
    pa.field("horizon_sessions", pa.int32(), nullable=False),
    pa.field("available_on", pa.date32()),
    pa.field("interior_missing_sessions", pa.int32()),
])


def target_settings(config: ResearchConfig):
    horizons = config.forward_return_horizons
    if (not horizons or len(set(horizons)) != len(horizons)
            or any(type(h) is not int or h <= 0 for h in horizons)):
        raise ValueError("Forward horizons must be unique positive session offsets.")
    if config.target_interior_policy != "endpoints_only":
        raise ValueError("The integrated QCD target uses exact endpoints with flagged interior gaps.")
    return dict(horizons=list(horizons), price_field="adj_close", price_basis=SPLIT_ADJUSTED,
                anchor="session_t_close", formula="P(t+h)/P(t)-1",
                interior_policy="endpoints_only", label_availability="after_end_session_close",
                cash_dividends_included=False)


@dataclass
class ForwardTargetResult:
    table: pa.Table
    summary: list[dict]


class SessionForwardTargetBuilder:
    def __init__(self, inputs: FactorInputs, price_basis_by_ticker, config: ResearchConfig = CONFIG):
        observed_tickers = {ticker for (_, ticker), observation in inputs.observations.items()
                            if observation.observed}
        if any(price_basis_by_ticker.get(ticker) != SPLIT_ADJUSTED for ticker in observed_tickers):
            raise ValueError("Forward targets require approved split-adjusted close aliases for observed tickers.")
        self.inputs = inputs
        self.config = config
        self.settings = target_settings(config)

    def build_table(self, horizons=None):
        horizons = tuple(horizons) if horizons is not None else self.config.forward_return_horizons
        if not horizons or len(set(horizons)) != len(horizons) or any(type(h) is not int or h <= 0 for h in horizons):
            raise ValueError("Forward horizons must be unique positive session offsets.")
        panel = MarketPanel(self.inputs)
        price = panel.field("adj_close").where(panel.field("adj_close").gt(0))
        missing = price.isna().astype(float)
        n, k = len(self.inputs.sessions), len(self.inputs.tickers)
        dates = pa.array(np.repeat(np.array(self.inputs.sessions, dtype="datetime64[D]"), k), type=pa.date32())
        tickers = pa.array(np.tile(self.inputs.tickers, n))
        tables, summaries = [], []
        for horizon in horizons:
            values = price.shift(-horizon) / price - 1
            values = values.replace([np.inf, -np.inf], np.nan)
            ends = [self.inputs.sessions[i+horizon] if i+horizon < n else None for i in range(n)]
            end_array = pa.array([day for day in ends for _ in self.inputs.tickers], type=pa.date32())
            array = pa.array(values.to_numpy().ravel(), type=pa.float64(), from_pandas=True)
            available = pc.if_else(pc.is_valid(array), end_array, pa.scalar(None, pa.date32()))
            # The interior is explicitly measured, without imputing a path.
            interior = (missing.rolling(horizon+1).sum().shift(-horizon)
                        - missing - missing.shift(-horizon))
            interior_array = pa.array(interior.to_numpy().ravel(), type=pa.int32(), from_pandas=True)
            target_id = f"fwd_ret_{horizon}d"
            tables.append(pa.Table.from_arrays([
                dates, tickers, end_array, array, pa.repeat(pa.scalar(target_id), n*k),
                pa.repeat(pa.scalar(horizon, pa.int32()), n*k), available, interior_array,
            ], schema=TARGET_SCHEMA))
            valid = values.notna()
            valid_counts = valid.sum(axis=1)
            summary = dict(
                target_id=target_id, horizon_sessions=horizon, rows=n*k,
                valid_labels=int(valid.to_numpy().sum()), missing_labels=int(values.isna().to_numpy().sum()),
                terminal_without_end_session=min(n,horizon)*k,
                valid_labels_with_interior_gaps=int((valid & interior.gt(0)).to_numpy().sum()),
                first_anchor=next((str(day) for day,c in zip(self.inputs.sessions,valid_counts) if c),None),
                last_anchor=next((str(day) for day,c in reversed(list(zip(self.inputs.sessions,valid_counts))) if c),None),
                last_label_available=next((str(end) for end,c in reversed(list(zip(ends,valid_counts))) if c),None),
            )
            summaries.append(summary)
        return ForwardTargetResult(pa.concat_tables(tables), summaries)

    def build(self, horizons=None):
        return self.build_table(horizons).table.to_pylist()
