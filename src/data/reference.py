"""Local monthly FF3 and a benchmark entry point for the market cache."""
import csv
import hashlib
import io
import math
from calendar import monthrange
from datetime import date

import pyarrow as pa

from ..config import CONFIG, ResearchConfig
from ..contracts import FF3Row
from ..paths import FF3_PARQUET, FF3_REPORT, FF3_SOURCE, owned_output_path
from .market import MarketDataResult, load_market_data
from .storage import read_json, read_parquet, utc_now, write_json, write_parquet

_SOURCE_COLUMNS = ("Mkt-RF", "SMB", "HML", "RF")
_VALUE_COLUMNS = ("mkt_rf", "smb", "hml", "rf")
_MISSING_SENTINELS = {-99.99, -999.0}
_SCHEMA = pa.schema([
    pa.field("date", pa.date32(), nullable=False),
    pa.field("available_on", pa.date32()),
    *(pa.field(column, pa.float64(), nullable=False) for column in _VALUE_COLUMNS),
])
_TRANSFORMATION = {
    "frequency": "monthly",
    "source_units": "percent",
    "units": "decimal_return",
    "value_conversion": "divide_by_100",
    "observation_date": "calendar_month_end",
    "publication_availability": "unknown",
    "source_columns": dict(zip(_SOURCE_COLUMNS, _VALUE_COLUMNS)),
}


def _validate_ff3(rows: list[FF3Row]) -> None:
    if not rows:
        raise ValueError("FF3 monthly section has no observations.")
    seen = set()
    previous = None
    for row in rows:
        day = row["date"]
        month = day.year * 12 + day.month
        if day.day != monthrange(day.year, day.month)[1] or row["available_on"] is not None:
            raise ValueError("Invalid FF3 observation date or publication availability.")
        if month in seen:
            raise ValueError(f"Duplicate FF3 month {day:%Y-%m}.")
        if previous is not None:
            if month < previous:
                raise ValueError(f"FF3 months are out of chronological order at {day:%Y-%m}.")
            if month != previous + 1:
                raise ValueError(f"Missing FF3 month before {day:%Y-%m}.")
        if any(row[column] is None or not math.isfinite(row[column]) for column in _VALUE_COLUMNS):
            raise ValueError(f"Missing or nonfinite FF3 value in {day:%Y-%m}.")
        seen.add(month)
        previous = month


def parse_ff3_monthly(text: str) -> list[FF3Row]:
    """Parse the first FF3 header and its monthly observations in source order."""
    rows = []
    in_monthly = False
    reader = csv.reader(io.StringIO(text.removeprefix("\ufeff")), strict=True)
    for cells in reader:
        cells = [cell.strip() for cell in cells]
        if not cells or not any(cells):
            continue
        if not in_monthly:
            in_monthly = tuple(cells[1:]) == _SOURCE_COLUMNS
            continue
        period = cells[0]
        if period.lower().startswith("annual") or (period.isascii() and period.isdecimal() and len(period) == 4):
            break
        if rows and not period[:1].isdigit() and period and not any(cells[1:]):
            break  # Text-only footer after observations.
        if len(cells) != 5 or len(period) != 6 or not period.isascii() or not period.isdecimal():
            raise ValueError(f"Invalid FF3 monthly row at CSV line {reader.line_num}.")
        try:
            year, month = int(period[:4]), int(period[4:])
            day = date(year, month, monthrange(year, month)[1])
            values = [float(value) for value in cells[1:]]
        except ValueError:
            raise ValueError(f"Invalid FF3 month or numeric value at CSV line {reader.line_num}.") from None
        if any(not math.isfinite(value) or value in _MISSING_SENTINELS for value in values):
            raise ValueError(f"Missing or nonfinite FF3 value in {day:%Y-%m}.")
        rows.append({"date": day, "available_on": None,
                     **dict(zip(_VALUE_COLUMNS, (value / 100 for value in values)))})
    if not in_monthly:
        raise ValueError("FF3 monthly factor header was not found.")
    _validate_ff3(rows)
    return rows


def _coverage(rows: list[FF3Row]) -> dict:
    return {"row_count": len(rows), "first_month_end": rows[0]["date"].isoformat(),
            "last_month_end": rows[-1]["date"].isoformat()}


def load_ff3_monthly() -> list[FF3Row]:
    """Load validated FF3 rows and rebuild stale or invalid cache from local CSV."""
    source = owned_output_path(FF3_SOURCE)
    if source.suffix.lower() != ".csv" or not source.is_relative_to(owned_output_path(FF3_SOURCE.parent)):
        raise ValueError("FF3 source must resolve to a CSV inside the reference directory.")
    payload = source.read_bytes()
    expected = {
        "schema_version": 1,
        "source": FF3_SOURCE.as_posix(),
        "source_sha256": hashlib.sha256(payload).hexdigest(),
        "parquet": FF3_PARQUET.as_posix(),
        "transformation": _TRANSFORMATION,
    }
    try:
        report = read_json(FF3_REPORT)
        if not isinstance(report, dict) or any(report.get(key) != value for key, value in expected.items()):
            raise ValueError("FF3 cache provenance differs from the local source.")
        table = read_parquet(FF3_PARQUET, report["data_sha256"])
        if table.schema != _SCHEMA:
            raise ValueError("FF3 Parquet schema mismatch.")
        rows = table.to_pylist()
        _validate_ff3(rows)
        if report.get("coverage") != _coverage(rows):
            raise ValueError("FF3 cache coverage mismatch.")
        return rows
    except (OSError, ValueError, KeyError, TypeError, pa.ArrowException):
        pass

    # Parse before changing either cache file. Invalid source revisions fail closed.
    rows = parse_ff3_monthly(payload.decode("utf-8-sig"))
    checksum = write_parquet(FF3_PARQUET, pa.Table.from_pylist(rows, schema=_SCHEMA))
    write_json(FF3_REPORT, {
        **expected,
        "data_sha256": checksum,
        "coverage": _coverage(rows),
        "validation": "passed",
        "processed_at": utc_now(),
    })
    return rows


def load_spy_benchmark(start_date=None, end_date=None, config: ResearchConfig = CONFIG,
                       **market_options) -> MarketDataResult:
    """Request SPY through the existing local-first market-data loader."""
    return load_market_data(["SPY"], start_date, end_date, config, **market_options)
