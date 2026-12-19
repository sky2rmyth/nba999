# NBA V10 — isolated research and prediction system

This package is a new V10 implementation track. It does not import or modify V8/V9 model artifacts, databases, predictions, or training state.

## Release philosophy

High hit rate and long-run profitability are measured out-of-sample, not assumed. The system separates:
- model-only fair score / fair spread / fair total;
- market line and market-implied probability;
- calibrated probability;
- expected value after vig;
- final decision (side A / side B / PASS).

## Required release gates

1. Canonical event/team/market identity and home-spread sign contract.
2. Immutable time-stamped odds snapshots; opening and decision-time prices are distinct.
3. Chronological walk-forward validation and untouched final holdout.
4. Brier score, log loss, calibration, ROI, CLV, drawdown and confidence intervals.
5. No ATS model until actual historical spread labels are present.
6. No forced picks; missing/uncertain data results in PASS.

See [AUDIT.md](AUDIT.md) for the V9 code audit and migration plan.


## Independent append-only archive (V10)

- Page captures are stored under `data/page-captures/*.json`; capture-import workflows append idempotently to `data/market-history/` (snapshots, bookmaker observations and historical result labels).
- `DatasetStore.save_prediction` emits an immutable JSON event under `data/events/predictions/`. Each record retains the complete model output, market recommendation/decision, Monte Carlo run count and seed, simulation outputs and score parameters.
- `DatasetStore.settle` emits a separate immutable event under `data/events/settlements/`. Corrected post-game results create a new event; the SQL settlement table is the latest-state projection while the JSONL event history remains append-only.
- The `nba-v10-prediction-settlement-ledger.yml` workflow consumes pushed event files and appends them to `data/history/prediction-ledger.jsonl` and `data/history/settlement-ledger.jsonl`. Re-imports are idempotent; conflicting reuse of an event ID is rejected.
- Model training is intentionally manual-dispatch only. No model upgrade is authorized merely because new captures arrive; first validate labels, settlement coverage, leakage controls, calibration and walk-forward performance.

Runtime note: event JSON files must be committed/pushed to this branch for the GitHub Actions ledger workflow to run. The V10 dataset store creates those files when its prediction/settlement methods execute; it does not silently claim a GitHub commit.

### Live-capture status

The NBA market-capture importer and automatic GitHub ledger workflow have passed trigger smoke tests and idempotent importer tests. No real NBA page capture has been committed to this V10 branch yet, so its production market ledger currently has no real NBA bookmaker observations. Do not substitute the test fixtures for training rows.
