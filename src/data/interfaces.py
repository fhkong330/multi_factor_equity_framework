"""Stage boundaries for row-oriented data processing.

The concrete row-oriented acquisition functions live in universe.py, polygon.py
and market.py. The processing functions live in processing.py and processed.py.
"""
from pathlib import Path
from typing import Protocol, Sequence

from ..contracts import EligibilityRow, MarketRow, ReturnRow


class MarketDataSource(Protocol):
    def load_local(self, path: Path) -> Sequence[MarketRow]: ...


class MarketCleaner(Protocol):
    def clean(self, rows: Sequence[MarketRow]) -> Sequence[MarketRow]: ...


class EligibilityBuilder(Protocol):
    def build(self, rows: Sequence[MarketRow]) -> Sequence[EligibilityRow]: ...


class ReturnBuilder(Protocol):
    def build(
        self, rows: Sequence[MarketRow], *, target_id: str
    ) -> Sequence[ReturnRow]: ...


class MarketCache(Protocol):
    """Any implementation must guard destinations with owned_output_path."""
    def read(self, relative_path: Path) -> Sequence[MarketRow]: ...

    def write(self, relative_path: Path, rows: Sequence[MarketRow]) -> None: ...

