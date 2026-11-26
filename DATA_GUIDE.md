# Data and interface guide

## Canonical market observations

The shared schema in `src/contracts.py` is `date, ticker, open, high, low, close, adj_close, volume`, uniquely keyed by `(date, ticker)`. Dates are calendar dates representing exchange sessions, not arbitrary timestamps; ticker strings retain provider identity. Numeric missing values remain missing. Do not infer listing dates, merge historical aliases or fabricate observations.

The Data implementation separates acquisition normalization, cleaning, validation, returns and historical eligibility. Market observations use Parquet; manifests, universe snapshots and coverage reports use JSON. Integration-owned paths are checked by `src/paths.py`. Raw and processed files remain distinct. Coverage manifests distinguish checked provider intervals from unchecked intervals; a checked empty response is not proof of complete observed bars. A missing bar on an exchange session differs from a weekend or holiday.

No historical data is included in this snapshot. Acquisition code is available for appropriately licensed independent use; the delivery verifier and demo prohibit network requests. Network permission defaults to false. Future authorized Polygon/Massive use requires `POLYGON_API_KEY`; `.env.example` is a placeholder only. Credential lookup prioritizes process environment variables. Never commit a real `.env` or credentials.

## Time and price conventions

`src/calendar.py` uses the established XNYS exchange calendar, validates bounds and returns sorted unique sessions. Completed calendar months use the last exchange session as the monthly signal date. Signal calculation is separate from execution; after-close information cannot be executed at the same close.

Polygon/Massive adjusted aggregates are split-adjusted, not dividend-inclusive total returns. Acquisition retains `adj_close=None`; the processing price-basis mapping is explicit. Do not invent a dividend-adjusted price from that field. Daily realized returns require consecutive exchange-session observations. Invalid, missing or off-calendar bars cannot create fabricated returns or eligibility history. Warm-up and decision-cutoff rules remain distinct from simple acquisition coverage.

## Alpha inputs and outputs

Factor inputs distinguish exchange sessions, observed bars, invalid keys, missing ticker/session observations, eligibility and information availability. Factors carry IDs, origin, category, tags, version, required inputs, lookback, axis and causal/legacy status. The registry excludes legacy noncausal entries by default. The public snapshot supplies demonstration factors; no production formula catalog is registered automatically.

Raw factors use `date, ticker, factor_id, value, observed_through, available_on`. Prepared features additionally retain source dates and availability. Calculators preserve warm-up missing values and do not apply the shared feature lag. Preprocessing applies the one-session lag once, with source-session eligibility and per-date normalization. Its public adaptation accepts explicitly registered causal factors, independently of the excluded production catalog. No global full-history rank or automatic missing-price fill is introduced.

Forward targets retain their horizon, start/end sessions and label availability. Evaluation and model selection match by decision date and ticker without shifting features again. Training-only feature selection uses only labels available by its explicit cutoff. Model imputation statistics are fitted on training observations, with a minimum observed-feature requirement at prediction time.

Prediction and portfolio Protocol definitions remain in module interfaces; archived production prediction loaders are not distributed. Consumers must supply independently prepared data with the same date, identity, feature-version and availability conventions.

## Risk and portfolio contracts

Monthly FF3 input fields are `Mkt-RF, SMB, HML, RF` in decimal monthly return units. The local CSV parser excludes annual sections, checks duplicate months and retains source checksums. No FF3 source CSV or processed values are included. Observation month-end is separate from publication availability; `available_on=None` must not be interpreted as immediately tradable. Exact historical release timestamps are not inferred.

The numerical FF3 module returns ordered exposures, factor covariance and diagonal specific variance. Stock covariance is reconstructed as `B F B^T + D` with consistent ticker ordering and monthly units. Alpha and Risk are independent inputs to candidate selection. Portfolio outputs use signed weights, preserve strategy IDs and distinguish target from drifting realized holdings.

The generic accounting engine expects executable session prices, signal/target schedules and explicit costs. It preserves signed positions and reports reconciled daily accounting. It is not a universal corporate-action processor. The private event-specific correction layer and historical evidence are excluded.

## Persistence and reproducibility

Only fictional demo outputs are distributed under `artifacts/evaluation/integration/demo/`: factor records, target weights, covariance, daily accounting and verification metadata. These are not historical research panels. All real raw/processed datasets, fitted models, prediction panels and production reports remain absent.

Run the commands in [README.md](README.md) to regenerate and inspect the synthetic demonstration. `tools/verify_public.py` writes sanitized local logs under ignored `cache/verification/`, validates project import origins and records dependency versions, checksums and the actual supported test count. [PUBLICATION_INVENTORY.csv](PUBLICATION_INVENTORY.csv) is a publication inventory, not a private data manifest. Its own checksum and the verification report checksum are intentionally omitted to avoid circular fingerprints.
