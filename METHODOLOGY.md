# Research methodology and distribution limits

This document describes original integration logic available in the public source. It does not report historical performance or certify a complete historical replay.

## Alpha research

Factors are discovered through a centralized metadata registry with explicit causal status and time-series/cross-sectional semantics. Session-aware panels retain missing observations instead of treating the previous observed ticker row as the previous exchange session. Per-date winsorization and standardization precede the single shared feature lag. Forward targets cover configurable trading-session horizons, including 5, 10 and 20 sessions.

Daily cross-sectional Pearson IC and Spearman Rank IC use pairwise-valid features and labels, excluding insufficient or constant cross-sections. ICIR is mean daily IC divided by its sample standard deviation, without annualization. Missing IC is not zero IC. Quantile diagnostics preserve ties rather than forcing separation of constant values; top-minus-bottom forward spreads are research diagnostics, not compounded strategy returns. Overlapping targets do not provide independent daily evidence of significance.

Factor selection is horizon-specific, supports either predictive sign and records exclusions using explicit training dates and label-availability cutoffs. Full-sample descriptive rankings must not select historical walk-forward features. Chronological training windows separate model fitting, inner validation and outer prediction, with explicit purges. Included model constructors cover OLS, Ridge, Lasso, ElasticNet, Random Forest and XGBoost. Hyperparameters and session-window defaults are centralized in `src/config.py`; they are research settings rather than optimized universal choices.

The migrated QCD and WorldQuant-style formulas, production catalog, production factor panels and archived training/batch orchestration are not distributed. Users can register independently cleared factors without changing downstream primitive interfaces. Public tests and the demo do not claim to validate the excluded formula collection.

## FF3 risk

The preferred research specification uses monthly OLS excess-stock returns against the three FF3 factors, a rolling 36-month window and at least 24 valid stock observations. Factor covariance is historical monthly sample covariance. Specific variance uses OLS residual degrees of freedom, including the intercept and three factor coefficients. `Sigma = B F B^T + D`; diagonal `D` assumes uncorrelated stock-specific residuals. Historical RF belongs to the supplied FF3 data, not a duplicated risk-free source.

Risk does not use Alpha-style inner/outer purging. Information availability still matters: observation month-end does not establish factor publication time. The implemented availability assumption must be disclosed and replaced by stronger release evidence where available. The public source includes numerical estimation, not historical inputs or saved risk snapshots. No independent forward portfolio-risk validation is claimed.

## Portfolio construction

Alpha/risk alignment checks identities, dates, covariance ordering and available inputs. Candidate construction supports global long/short selection and an optional FF3-exposure diversification stage using standardization, PCA and KMeans. Shared allocation routines support signed Equal Weight, Max Sharpe and Mean-Variance Utility weights through explicit gross/net/position constraints and SLSQP where applicable.

Clustering changes candidate composition; controlled comparisons should otherwise hold predictions, risk inputs, schedules and evaluation conventions fixed. Forecast return-to-risk diagnostics are not realized investment performance. No preferred strategy is presented here as a final winner, and no historical candidates or weights are included.

## Backtesting and evaluation

The original generic engine separates signal calculation from execution, uses executable session prices, handles weight drift and applies explicit transaction and short-borrow costs. Missing execution prices may defer implementation under the configured policy. Daily cash/position/PnL reconciliation is tested. Financing, collateral, execution and corporate actions are simplified. This snapshot omits private event-specific corrected accounting and associated evidence; it must not be used to imply those historical cases were repaired by the generic engine.

Evaluation includes realized daily metrics, drawdown, benchmark/RF comparisons, controlled strategy comparisons, side attribution and predicted-versus-realized diagnostics. Annualization conventions are explicit in configuration and code. The public demo illustrates accounting on fictional inputs only; there are no public historical NAVs, Sharpe ratios or performance rankings.

## Interpretation and future quality gate

Current-universe survivorship, ticker identity changes, missing history, split/dividend semantics, assumed FF3 release timing, overlapping labels, selection bias and limited independent evaluation remain material limitations. Corporate-action problems discovered after training cannot be made harmless merely by adjusting a later accounting path; upstream factors, labels and model selection may remain affected.

Before future expensive research, a pre-training data-quality gate should verify and persist instrument identity, listing evidence, corporate actions, price basis, dividends, session gaps, constituent vintage and feature/label/publication availability. Passing synthetic software tests does not substitute for that market-data audit or independent investment validation.
