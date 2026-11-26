"""Central factor discovery and callable bindings."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..inputs import FactorWindow
    from collections.abc import Callable, Mapping

from .metadata import FactorCategory, FactorSource, FactorSpec, FactorVariant


class FactorRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, FactorSpec] = {}
        self._calculations = {}
        self._panel_calculations = {}

    def register(self, spec: FactorSpec, calculation: "Callable[[FactorWindow], Mapping[str, float | None]] | None" = None,
                 *, panel_calculation=None) -> None:
        if not isinstance(spec, FactorSpec):
            raise TypeError("Registration requires FactorSpec metadata.")
        if not spec.factor_id or spec.factor_id in self._specs:
            raise ValueError("Factor ID must be nonempty and unique.")
        if panel_calculation is not None and not callable(panel_calculation):
            raise TypeError("Panel calculation must be callable.")
        self._specs[spec.factor_id] = spec
        if calculation is not None:
            if not callable(calculation):
                del self._specs[spec.factor_id]
                raise TypeError("Factor calculation must be callable.")
            self._calculations[spec.factor_id] = calculation
        if panel_calculation is not None:
            self._panel_calculations[spec.factor_id] = panel_calculation

    def get(self, factor_id: str) -> FactorSpec:
        return self._specs[factor_id]

    def calculation(self, factor_id: str):
        self.get(factor_id)
        if factor_id not in self._calculations:
            raise ValueError(f"No calculation registered for {factor_id}.")
        return self._calculations[factor_id]

    def panel_calculation(self, factor_id: str):
        self.get(factor_id)
        return self._panel_calculations.get(factor_id)

    def select(
        self,
        *,
        category: FactorCategory | None = None,
        source: FactorSource | None = None,
        tags: tuple[str, ...] = (),
        include_legacy: bool = False,
        factor_ids: tuple[str, ...] | None = None,
        version: str | None = None,
        variant: FactorVariant | None = None,
    ) -> tuple[FactorSpec, ...]:
        """Require all supplied tags; order deterministically by unique ID."""
        if factor_ids is not None:
            for factor_id in factor_ids:
                self.get(factor_id)
        return tuple(
            spec for _, spec in sorted(self._specs.items())
            if (category is None or spec.category == category)
            and (source is None or spec.source == source)
            and set(tags).issubset(spec.tags)
            and (factor_ids is None or spec.factor_id in factor_ids)
            and (version is None or spec.version == version)
            and (variant is None or spec.variant == variant)
            and (include_legacy or variant == FactorVariant.LEGACY or spec.variant != FactorVariant.LEGACY)
        )


REGISTRY = FactorRegistry()

