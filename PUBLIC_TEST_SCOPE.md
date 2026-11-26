# Supported public verification

The source snapshot has its own test scope. Delivery ran 144 tests: 143 passed, one skipped because this Windows account cannot create the symlink fixture. Existing symlinks/junctions are rejected separately by the file audit. Joblib's physical-core lookup warning did not fail the suite. This does not claim the earlier private suite's test count or reproduce excluded production experiments. The authoritative actual count, skips, dependency versions and demo record are in [PUBLIC_VERIFICATION.json](PUBLIC_VERIFICATION.json).

## Included checks

- Mocked Wikipedia and Polygon responses, symbol normalization, retry handling, Parquet persistence, local-first coverage, checksums, invalidation and path protection.
- Synthetic FF3 parsing and units, annual-section exclusion, duplicate/missing values, cache invalidation and SPY loader reuse.
- Synthetic cleaning, session validation, consecutive-session returns, historical eligibility, XNYS holidays/exceptional closures, monthly schedules and Data Bundle cache behavior.
- Original registry/metadata/category/tag/causality checks and fictional factor interfaces.
- Selected known-answer synthetic FF3 OLS/covariance/RF, candidate alignment/PCA/KMeans, signed optimizer constraints, generic accounting and performance/diagnostic tests.
- New public integration checks: independent help and missing-input diagnostics, absent excluded formulas, chronological window ordering, training-only imputation, path protection and isolated fictional demonstration.

Tests use manual fictional fixtures and mocked provider responses, not distributed historical observations. Small numerical regression/optimization/model-fit fixtures are allowed; no production training, risk batch or optimization is repeated.

## Deliberate exclusions

Formula migration and production-panel tests cannot run without the excluded factor collection. Tests for private artifact stores, protection inventories, archived prediction/covariance loaders, private replay/finalization pipelines and event-specific historical evidence are not distributed. Numerical test subsets retain their existing assertions; adapter-dependent methods and imports are removed rather than changing expected mathematical results. Existing third-party warnings are not suppressed merely to make a clean log.

## Reproduce

From an environment installed as described in [README.md](README.md):

```powershell
python -B -m unittest discover -s tests
```

## Pre-publication delivery verification

Before Git initialization, the existing delivery verifier can be run with:

```powershell
python -B tools/verify_public.py --delivery
```

This is a pre-publication check, not a normal post-publication Quick Start command: `--delivery` requires Git to remain uninitialized. No new post-publication verification mode is introduced here. The supported regression test command above remains separate.

The verifier executes fresh Python processes with user-site/PYTHONPATH isolation, verifies every imported project module resolves inside this snapshot and blocks actual credential-file and network access. It exercises help/demo/tests and verifies exit status 2 for intentionally unavailable historical report modes. It also audits file-level publication membership and relative documentation links. Recorded delivery verification is not a Git clone test.

Delivery used an existing dependency-only verification environment read-only; virtual environments are not distributed. Sanitized logs and test scratch files stay in ignored cache/test directories. The synthetic output report is inspectable without a running kernel.
