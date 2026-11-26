"""Factor identity and provenance, independent of dataframe libraries."""
from dataclasses import dataclass
from enum import Enum
import re

from ...contracts import MARKET_COLUMNS


class FactorCategory(str, Enum):
    MOMENTUM = "momentum"
    REVERSAL = "reversal"
    VOLATILITY = "volatility"
    PRICE_VOLUME = "price_volume"
    RANGE_LOCATION = "range_location"
    COMPOSITE_TECHNICAL = "composite_technical"


class FactorSource(str, Enum):
    QCD = "qcd"
    WORLDQUANT_STYLE = "worldquant_style"
    DEMONSTRATION = "demonstration"


class CalculationAxis(str, Enum):
    TIME_SERIES = "time_series"
    CROSS_SECTIONAL = "cross_sectional"
    PANEL = "panel"


class FactorVariant(str, Enum):
    LEGACY = "legacy"
    CAUSAL = "causal"


@dataclass(frozen=True)
class FactorSpec:
    # Globally unique versioned ID, e.g. worldquant_style.alpha_3.causal.v1.
    factor_id: str
    name: str
    source: FactorSource | str
    source_reference: str  # Relative source path plus function; never credentials.
    category: FactorCategory
    version: str
    variant: FactorVariant
    required_inputs: tuple[str, ...]
    lookback_sessions: int | None  # None means not yet established.
    calculation_axis: CalculationAxis
    description: str
    tags: tuple[str, ...] = ()
    lag_policy: str = "shared_one_session"
    source_factor_id: str | None = None
    minimum_observations: int | None = None
    window_policy: str = "complete"
    implementation_status: str = "executable"

    def __post_init__(self) -> None:
        for label in ("factor_id", "name", "source", "source_reference", "version", "description"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"Factor {label} must be a nonempty trimmed string.")
        if not re.fullmatch(r"[a-z][a-z0-9_.-]*", self.factor_id):
            raise ValueError("Factor ID must use lowercase namespace characters.")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.source):
            raise ValueError("Factor origin must be a lowercase namespace.")
        if not isinstance(self.category, FactorCategory) or not isinstance(self.variant, FactorVariant):
            raise ValueError("Factor category and variant must use their declared enums.")
        if not isinstance(self.calculation_axis, CalculationAxis):
            raise ValueError("Factor calculation axis must be explicit.")
        for label in ("required_inputs", "tags"):
            values = getattr(self, label)
            if (not isinstance(values, tuple)
                    or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f"Factor {label} must contain unique strings in a tuple.")
        if not self.required_inputs or not set(self.required_inputs).issubset(MARKET_COLUMNS[2:]):
            raise ValueError("Required inputs must name canonical numeric market fields.")
        if self.lookback_sessions is not None and (
                type(self.lookback_sessions) is not int or self.lookback_sessions < 1):
            raise ValueError("Lookback must be a positive session count.")
        if self.variant == FactorVariant.CAUSAL and self.lookback_sessions is None:
            raise ValueError("Causal factors require an established minimum session lookback.")
        if self.lag_policy != "shared_one_session":
            raise ValueError("The shared preprocessor owns the one-session feature lag.")
        if self.minimum_observations is not None and (
                type(self.minimum_observations) is not int or self.minimum_observations < 1
                or self.lookback_sessions is None or self.minimum_observations > self.lookback_sessions):
            raise ValueError("Minimum observations must be positive and within the lookback.")
        if self.window_policy not in {"complete", "source_partial_initial"}:
            raise ValueError("Unknown factor window policy.")
        if self.window_policy != "complete" and self.minimum_observations is None:
            raise ValueError("Partial windows require an explicit minimum observation count.")
        if self.implementation_status not in {"executable", "trace_only"}:
            raise ValueError("Unknown implementation status.")

