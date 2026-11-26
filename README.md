# Integrated Quantitative Equity Research Framework

An end-to-end Python research framework connecting alpha discovery, machine learning, factor-based risk modeling, long/short portfolio construction, transaction-cost-aware backtesting and performance evaluation. This public source snapshot provides the core methods and an offline synthetic demonstration; historical experiment replay is not included.

## Project Overview

The project investigates how predictive equity signals and factor-based risk estimates translate into portfolio decisions and realized investment outcomes. Its central research questions are:

- How stable are price/volume signals across horizons and chronological training windows?
- Does FF3-exposure clustering improve diversification relative to global alpha selection?
- How do allocation objectives, trading costs and weight drift affect realized outcomes?
- How well do predicted returns and risk describe subsequent portfolio behavior?

## Key Features

- Session-aware market-data validation, historical eligibility and local-first Parquet caching.
- An extensible causal factor registry, information-timing controls, IC/quantile diagnostics and training-only factor selection.
- Linear and tree-based model primitives with purged chronological training/validation windows.
- Monthly FF3 OLS exposures and reconstructible stock covariance components.
- Global or PCA/KMeans candidate selection with signed Equal Weight, Max Sharpe and Mean-Variance Utility allocation.
- Daily long/short accounting with transaction and borrowing costs, followed by performance and forecast diagnostics.

## Research Scope

The separately conducted historical research covered a current S&P 500 constituent snapshot, integrated price/volume factor collections, multiple model and selection experiments, rolling FF3 estimation, six portfolio strategies and gross/net daily backtesting. Some model experiments remained incomplete; completion of the framework does not imply completion of every experiment or independent validation of a winning strategy.

Historical numerical artifacts and research-scale counts are not distributed here because their publication permissions remain unresolved. The public demonstration uses fictional inputs and illustrates software interfaces, not historical investment results.

## System Architecture

```mermaid
flowchart TD
    D[Market Data and Processing] --> A[Alpha Research]
    D --> R[Risk Modeling]
    A --> P[Portfolio Construction]
    R --> P
    P --> B[Daily Long/Short Backtesting]
    D --> B
    B --> E[Performance Evaluation]
    A --> E
    R --> E
```

Alpha predictions and Risk estimates are separate inputs to Portfolio Construction. Evaluation compares realized outcomes with forecasts while retaining explicit date, ticker, unit and availability conventions.

| Stage | Included public implementation |
|---|---|
| Data | Acquisition utilities, schema validation, cleaning, consecutive-session returns, eligibility, XNYS calendar and Data Bundle |
| Alpha | Registry and metadata, demonstration factors, preprocessing, targets, IC/quantile evaluation, selection and model/window primitives |
| Risk | Monthly FF3 OLS, factor covariance, specific variance and numerical estimation interfaces |
| Portfolio | Input alignment, global and clustered candidates, signed allocation and weight/risk diagnostics |
| Backtesting | Generic daily accounting, deferred execution, weight drift, transaction costs and short-borrow costs |
| Evaluation | Performance, comparison, attribution and forecast-diagnostic mathematics |

## Research Methodology

Alpha calculations distinguish missing ticker/session observations from previous observed rows. Preprocessing applies the shared one-session feature lag once. Pairwise-valid Pearson and Spearman IC, unannualized ICIR, coverage and tie-aware quantile spreads support research diagnostics. Chronological model windows separate training, validation and prediction, with explicit purging and label-availability cutoffs. Included model primitives cover OLS, Ridge, Lasso, ElasticNet, Random Forest and XGBoost.

Risk uses monthly FF3 excess-return OLS, a preferred rolling 36-month window and a minimum of 24 valid stock observations. Stock covariance is reconstructed as `Sigma = B F B^T + D`, with historical factor covariance and diagonal residual variance. Factor observation dates remain distinct from assumed publication availability.

Portfolio methods compare global alpha selection with FF3-exposure PCA/KMeans diversification, holding shared inputs and allocation conventions fixed where appropriate. The generic backtester separates signals from execution and reconciles daily signed positions and cash. Evaluation covers return, drawdown, risk, costs and forecast diagnostics. These are research methods, not a claim of independent investment validation. See [methodology](METHODOLOGY.md) for details.

## Quick Start

Python 3.12 is the tested baseline; snapshot verification used Python 3.12.6 on Windows. Create an independent environment and install dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -c requirements-verified-py312.txt
```

Installation commands are instructions and were not executed during snapshot preparation. The constraints capture tested direct versions, not a complete cross-platform lockfile. No packages or environments are bundled.

The following entry points were verified offline in fresh Python processes using the existing verification environment, with user-site packages and inherited Python paths disabled:

```powershell
python -B -m src --help
python -B -m src --demo
python -B -m unittest discover -s tests
```

No API key or historical dataset is needed for these commands. Tests use fictional fixtures and mocked providers. The [test guide](PUBLIC_TEST_SCOPE.md) separates normal regression checks from pre-publication delivery verification. Exact dependency versions and check outcomes are in [PUBLIC_VERIFICATION.json](PUBLIC_VERIFICATION.json).

## Synthetic Demonstration

The demo passes fictional observations through factor, risk-snapshot, signed-weight, accounting and evaluation interfaces. It does not train production models, estimate production risk or run a production optimizer. Its CSV outputs and verification JSON are saved under `artifacts/evaluation/integration/demo/` and can be inspected without a running notebook.

Toy NAV and returns are **not investment performance**. Numerical regression tests also exercise small synthetic model fits, OLS risk estimation and optimization. The supported suite runs 144 tests: 143 pass and one Windows symlink-creation fixture is skipped for account permissions. Existing symlinks and junctions are checked separately by the publication audit. Joblib may warn that physical-core discovery is unavailable and fall back to logical cores.

## Repository Structure

```text
src/
  data/          acquisition, storage and processing
  alpha/         factor registry and research primitives
  risk/          FF3 numerical routines
  optimization/  candidates, clustering and signed allocation
  backtest/      generic daily accounting
  evaluation/    metrics and diagnostics
  integration/   public entry point and synthetic demo
tests/           fictional fixtures and numerical regression checks
tools/           publication verification
artifacts/evaluation/integration/demo/  synthetic outputs only
```

## Public Release Scope

Historical numerical research is retained separately. Historical replay is unavailable in this public snapshot. Production-specific factor collections and batch adapters are excluded, together with historical market/FF3 data, fitted models, predictions, portfolios, real performance outputs and figures. Supplying market data alone does not reproduce the complete private experiment: cleared factor implementations and production orchestration would also be required.

The source APIs support independently constructed inputs. Historical inspection/report modes deliberately return an unavailable-input diagnostic with exit status 2; they do not silently retrain or rebuild research. The generic accounting engine excludes private event-specific corporate-action corrections and their supporting evidence.

No software license has been selected or granted by this snapshot. Provider data permissions and excluded formula rights remain unresolved. The owner must decide the software licensing policy before publication. See [publication scope](PUBLIC_ARTIFACTS.md) for the file-level allowlist and distribution boundaries.

## Research Limitations

Current-constituent universes introduce survivorship bias. Historical ticker identity, missing sessions, corporate actions, adjustment consistency and dividend treatment require explicit review before training. Split-adjusted price-only returns are not dividend-inclusive total returns. Assumed FF3 publication timing is not exact historical release evidence.

Overlapping labels, model/strategy selection and limited independent evaluation constrain predictive claims. Simplified execution, borrowing, financing, collateral and cash assumptions limit economic interpretation. No strategy is designated an independently validated winner. Later accounting corrections cannot by themselves remove upstream contamination of factors, targets or model selection. A future pre-training quality gate should persist identity, action, coverage, price-basis and availability checks before expensive research.

## Detailed Documentation

- [Methodology and research limitations](METHODOLOGY.md)
- [Data contracts, timing and storage](DATA_GUIDE.md)
- [Supported tests and pre-publication verification](PUBLIC_TEST_SCOPE.md)
- [Public release and licensing scope](PUBLIC_ARTIFACTS.md)
- [Explicit publication allowlist](publication_allowlist.json)
- [Publication inventory and checksums](PUBLICATION_INVENTORY.csv)
- [Executed verification results](PUBLIC_VERIFICATION.json)
