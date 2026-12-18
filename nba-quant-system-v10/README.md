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
