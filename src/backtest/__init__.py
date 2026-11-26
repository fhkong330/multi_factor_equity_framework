"""Backtesting interfaces and cache-only finalization command dispatch.

The historical __main__.py is pinned by the Task 8B.1 preservation inventory.
Dispatch new flags here only for an explicit ``python -m src.backtest`` launch;
ordinary imports and historical smoke/inspect positional commands are unchanged.
"""
import sys

if '-m' in sys.orig_argv:
    _index = sys.orig_argv.index('-m')
    if (sys.orig_argv[_index + 1:_index + 2] == ['src.backtest']
            and not any(arg in ('smoke', 'inspect') for arg in sys.argv[1:])):
        from .finalization import main
        main()
        raise SystemExit(0)

