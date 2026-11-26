"""Project CLI with lazy local versus public-mode dispatch."""
import argparse
import json
import sys


def main(argv=None):
    p=argparse.ArgumentParser(description='Unified quant research: validated local artifacts or isolated offline synthetic demo. Never rebuilds production research.')
    for flag in ('inspect','report-only','verify','run-tests','demo','refresh-report'):p.add_argument('--'+flag,action='store_true')
    a=p.parse_args(argv)
    if a.inspect and a.refresh_report:p.error('--inspect is read-only; cannot refresh reports.')
    if a.demo:
        if any((a.inspect,a.report_only,a.verify,a.run_tests,a.refresh_report)):p.error('--demo is separate from production verification/report modes.')
        from .demo import execute
        return execute()
    if a.run_tests:
        import unittest
        result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_project_integration'))
        if not result.wasSuccessful():raise SystemExit(1)
    try:
        from .runner import execute
        return execute(inspect_only=a.inspect,refresh_report=a.refresh_report)
    except (ValueError,OSError) as error:
        print(json.dumps(dict(status='blocked',message=str(error),automatic_recomputation=False,public_alternative='python -B -m src --demo')),file=sys.stderr)
        raise SystemExit(2)
