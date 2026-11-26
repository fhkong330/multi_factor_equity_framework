"""Reproducible offline factor-library demonstration and local inventory."""
import csv
import argparse
import io
import unittest
from dataclasses import asdict
from datetime import date
from unittest.mock import patch

import pyarrow as pa

from ..config import CONFIG
from ..data.storage import _write_bytes, fingerprint, read_json, read_parquet, write_json, write_parquet
from ..paths import ALPHA_LIBRARY_ARTIFACTS, owned_output_path
from .inputs import FactorInputs
from .library.calculator import RegisteredFactorCalculator
from .library.demonstration import register_demonstrations
from .library.registry import REGISTRY


def synthetic_inputs(*, extended: bool = False) -> FactorInputs:
    sessions = (date(2024, 1, 12), date(2024, 1, 16), date(2024, 1, 17))
    if extended:
        sessions += (date(2024, 1, 18),)
    rows = []
    for index, day in enumerate(sessions):
        for ticker, base in (("AAA", 100), ("BBB", 200)):
            if index == 1 and ticker == "BBB":
                continue
            close = base + 2 * index
            rows.append(dict(date=day, ticker=ticker, open=close, high=close + 1,
                             low=close - 1, close=close, adj_close=close, volume=1000.0))
    return FactorInputs.from_market(
        rows, sessions, tickers=("AAA", "BBB"), invalid_keys=set(),
        eligibility=[dict(date=row["date"], ticker=row["ticker"], eligible=True) for row in rows],
    )


def verify_library() -> dict:
    """Write inventory, raw demonstration values and a self-checking manifest."""
    if REGISTRY.select(include_legacy=True):
        raise ValueError("Run this demonstration from a fresh Python process.")
    register_demonstrations(REGISTRY)
    calculator = RegisteredFactorCalculator(REGISTRY)
    inputs = synthetic_inputs()
    blocked = AssertionError("Network or credential access prohibited during factor verification.")
    with (patch("socket.socket.connect", side_effect=blocked),
          patch("src.data.http.open_request", side_effect=blocked),
          patch("src.data.polygon.get_polygon_api_key", side_effect=blocked)):
        rows = calculator.calculate(inputs)
        extended = calculator.calculate(synthetic_inputs(extended=True))
    assert rows == [row for row in extended if row["date"] <= inputs.sessions[-1]]
    values = {(row["date"], row["ticker"], row["factor_id"]): row for row in rows}
    delta = "demonstration.close_delta.causal.v1"
    assert values[inputs.sessions[1], "AAA", delta]["value"] == 2.0
    assert values[inputs.sessions[1], "AAA", delta]["available_on"] == inputs.sessions[1]
    assert values[inputs.sessions[2], "BBB", delta]["value"] is None
    specs = [asdict(spec) for spec in REGISTRY.select()]
    inventory_path = ALPHA_LIBRARY_ARTIFACTS / "inventory.csv"
    output_path = ALPHA_LIBRARY_ARTIFACTS / "demonstration_factors.parquet"
    report_path = ALPHA_LIBRARY_ARTIFACTS / "verification.json"
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(specs[0]))
    writer.writeheader()
    for spec in specs:
        writer.writerow({key: "|".join(value) if isinstance(value, tuple) else value for key, value in spec.items()})
    _write_bytes(inventory_path, buffer.getvalue().encode("utf-8"), ".csv", {"artifacts"})
    schema = pa.schema([
        pa.field("date", pa.date32(), nullable=False), pa.field("ticker", pa.string(), nullable=False),
        pa.field("factor_id", pa.string(), nullable=False), pa.field("value", pa.float64()),
        pa.field("observed_through", pa.date32()), pa.field("available_on", pa.date32()),
    ])
    checksum = write_parquet(output_path, pa.Table.from_pylist(rows, schema=schema))
    assert read_parquet(output_path, checksum).to_pylist() == rows
    source_rows = [dict(observation.market) for observation in inputs.observations.values()]
    report = {
        "status": "passed", "scope": "synthetic_factor_library_foundation",
        "implemented_factors": specs, "factor_count": len(specs), "output_rows": len(rows),
        "nonnull_rows": sum(row["value"] is not None for row in rows),
        "configuration": {"shared_feature_lag_sessions": CONFIG.feature_lag_sessions,
                          "calculation_lag_sessions": 0, "raw_availability": "after_current_session_close"},
        "input": {"sessions": list(inputs.sessions), "tickers": inputs.tickers,
                  "market_sha256": fingerprint(source_rows),
                  "sessions_sha256": fingerprint(inputs.sessions)},
        "checks": {"prefix_extension_invariance": True, "exact_previous_session": True,
                   "raw_factor_unlagged": True, "parquet_round_trip": True,
                   "network_and_credential_lookup_blocked": True},
        "outputs": {"inventory": inventory_path.as_posix(), "parquet": output_path.as_posix(),
                    "parquet_sha256": checksum, "verification": report_path.as_posix()},
        "pending_collections": {"qcd": 15, "worldquant_style": 30},
    }
    write_json(report_path, report)
    assert read_json(report_path)["status"] == "passed"
    return report


def inspect_saved_verification() -> dict:
    """Verify persisted artifacts from a fresh process without recalculation."""
    report = read_json(ALPHA_LIBRARY_ARTIFACTS / "verification.json")
    outputs = report["outputs"]
    table = read_parquet(outputs["parquet"], outputs["parquet_sha256"])
    assert table.num_rows == report["output_rows"]
    with owned_output_path(outputs["inventory"]).open(encoding="utf-8", newline="") as stream:
        inventory = list(csv.DictReader(stream))
    assert len(inventory) == report["factor_count"]
    assert {row["factor_id"] for row in inventory} == {
        row["factor_id"] for row in report["implemented_factors"]
    }
    print(f"Reloaded {len(inventory)} inventory records and {table.num_rows} raw factor rows with checksum validation.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tests", action="store_true", help="Also run and persist the offline regression outcome.")
    parser.add_argument("--inspect", action="store_true", help="Reload existing artifacts and verify their consistency.")
    args = parser.parse_args()
    if args.inspect and args.run_tests:
        parser.error("--inspect and --run-tests are mutually exclusive.")
    report = inspect_saved_verification() if args.inspect else verify_library()
    if args.run_tests:
        suite = unittest.defaultTestLoader.discover("tests")
        outcome = unittest.TextTestRunner(verbosity=1).run(suite)
        report["tests"] = {
            "command": ".\\.venv\\Scripts\\python.exe -B -m src.alpha.verify_library --run-tests",
            "run": outcome.testsRun, "failures": len(outcome.failures), "errors": len(outcome.errors),
            "skipped": len(outcome.skipped), "skip_reasons": [reason for _, reason in outcome.skipped],
            "passed": outcome.testsRun - len(outcome.failures) - len(outcome.errors) - len(outcome.skipped),
        }
        report["status"] = "passed" if outcome.wasSuccessful() else "failed"
        write_json(ALPHA_LIBRARY_ARTIFACTS / "verification.json", report)
    print(f"Verified {report['factor_count']} synthetic factors and {report['output_rows']} rows. "
          f"Report saved to {report['outputs']['verification']}")
    raise SystemExit(report["status"] != "passed")
