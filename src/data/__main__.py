"""Acquisition-only entry point. Network remains opt-in; no research pipeline."""
import argparse
from dataclasses import replace

from ..config import CONFIG
from .http import AcquisitionError
from .market import load_market_data
from .storage import CacheValidationError
from .universe import load_universe


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Wikipedia / Polygon historical acquisition")
    parser.add_argument("--start", default=CONFIG.historical_start)
    parser.add_argument("--end", default=CONFIG.historical_end)
    parser.add_argument("--ticker", action="append", help="Repeat for specific symbols (including SPY); otherwise use S&P 500")
    parser.add_argument("--allow-network", action="store_true", help="Explicitly enable external acquisition")
    parser.add_argument("--refresh-universe", action="store_true", help="Retrieve a new constituent snapshot")
    args = parser.parse_args()
    config = replace(CONFIG, allow_network=args.allow_network)
    try:
        if args.ticker and args.refresh_universe:
            raise ValueError("--refresh-universe cannot be combined with an explicit ticker list.")
        universe = args.ticker or load_universe(config, refresh=args.refresh_universe)
        result = load_market_data(universe, args.start, args.end, config)
    except (AcquisitionError, CacheValidationError, ValueError) as exc:
        # Project-defined messages exclude credentials and provider response bodies.
        parser.exit(2, f"Acquisition stopped: {exc}\n")
    print(f"Acquisition checked: {len(result.rows)} bars; coverage report in artifacts/reports/.")


if __name__ == "__main__":
    main()
