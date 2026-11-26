"""Vectorized, session-aligned implementation of the existing raw-factor contract."""
import numpy as np
import pandas as pd

from ..inputs import FactorInputs


class MarketPanel:
    """Shared matrices built once from FactorInputs for all production factors."""

    def __init__(self, inputs: FactorInputs):
        self.inputs = inputs
        self.index = pd.Index(inputs.sessions, name="date")
        self.columns = pd.Index(inputs.tickers, name="ticker")
        records = []
        for (day, ticker), observation in inputs.observations.items():
            if day not in self.index:
                continue
            records.append({**observation.market, "_invalid": observation.invalid,
                            "_eligible": observation.eligible is True,
                            "_available": observation.available_on is not None
                            and observation.available_on <= day})
        frame = pd.DataFrame.from_records(records)
        self.fields = {}
        for field in inputs.input_fields - {"date", "ticker"}:
            if records:
                values = frame.pivot(index="date", columns="ticker", values=field).reindex(
                    index=self.index, columns=self.columns).astype(float)
            else:
                values = pd.DataFrame(np.nan, index=self.index, columns=self.columns)
            self.fields[field] = values.replace([np.inf, -np.inf], np.nan)
        def flag(field):
            if not records:
                return pd.DataFrame(False, index=self.index, columns=self.columns)
            return frame.pivot(index="date", columns="ticker", values=field).reindex(
                index=self.index, columns=self.columns).eq(True)
        self.valid = ~flag("_invalid") & flag("_available")
        self.eligible = flag("_eligible") & self.valid
        for field in self.fields:
            self.fields[field] = self.fields[field].where(self.valid)
        self._ready_cache = {}

    def field(self, field):
        return self.fields[field]

    def rank(self, value):
        """Same-date eligible equities, finite operand, average ties, percentile."""
        return value.replace([np.inf, -np.inf], np.nan).where(self.eligible).rank(axis=1, pct=True)

    def readiness(self, spec):
        key = spec.required_inputs, spec.lookback_sessions, spec.minimum_observations
        if key not in self._ready_cache:
            valid = self.valid.copy()
            for field in spec.required_inputs:
                valid &= self.fields[field].notna()
            complete = valid.rolling(spec.lookback_sessions, min_periods=spec.lookback_sessions).sum().eq(
                spec.lookback_sessions)
            if spec.minimum_observations is not None:
                # Source min_periods applies during initial contiguous history.
                # After a hole require a complete window, so old segments cannot
                # enter a partial rolling statistic across that hole.
                count = valid.cumsum()
                positions = pd.DataFrame(np.arange(len(valid))[:, None] + np.zeros(valid.shape),
                                         index=self.index, columns=self.columns)
                first = positions.where(valid).cummin().ffill()
                initial = valid & count.eq(positions - first + 1) & count.ge(spec.minimum_observations)
                complete |= initial
            self._ready_cache[key] = complete
        return self._ready_cache[key]

    def finalize(self, value, spec):
        if not isinstance(value, pd.DataFrame) or not value.index.equals(self.index) or not value.columns.equals(self.columns):
            raise ValueError("Factor panel axes differ from the canonical session/universe axes.")
        return value.replace([np.inf, -np.inf], np.nan).where(self.readiness(spec))


def divide(numerator, denominator):
    return numerator / denominator.replace(0, np.nan)


def change(price, periods=1):
    return divide(price, price.shift(periods)) - 1


def correlation(left, right, window):
    result = left.rolling(window).corr(right)
    varying_left = left.rolling(window).max().gt(left.rolling(window).min())
    varying_right = right.rolling(window).max().gt(right.rolling(window).min())
    return result.where(varying_left & varying_right).clip(-1, 1)


def ts_rank(values, window):
    return values.rolling(window).rank(method="average", pct=True)


def decay(values, window):
    weights = np.arange(1, window + 1, dtype=float)
    return values.rolling(window).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def less(left, right):
    return -(left < right).astype(float).where(left.notna() & right.notna())
