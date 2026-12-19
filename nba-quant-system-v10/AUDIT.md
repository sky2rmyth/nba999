# NBA V9 Audit — V10 Isolation Plan

Audit target: `sky2rmyth/nba999` default branch `main`
Audited commit: `0efa891a365e8906929fc16eef3cd4f2879348fb`
Date: 2026-12-18

## Executive result

The current codebase has useful data ingestion, feature construction, model training, odds parsing, persistence, Telegram, and review components. It is not safe to treat the current prediction output as a validated high-confidence betting model. The active prediction path has important inconsistencies between claimed and actual computation.

## Critical findings

### P0 — Simulation is not used by the active prediction path
`app/prediction_engine.py` computes total probabilities with `0.5 + diff / 18`, clipped to [0.05, 0.95]. It records `simulation_runs: 0`. The separate simulation modules are not called from this path. Therefore the current reported probabilities are formula outputs, not Monte Carlo frequencies.

### P0 — Market anchoring can contaminate the independent fair estimate
`total_model.calculate_predicted_total` anchors the raw pace/PPP estimate to the closing total using a fixed 0.65 weight and caps the edge at 15 points. `market_model.apply_market_calibration` compresses deviations beyond 12 points again. This is not a statistically learned calibration procedure and risks shrinking the model edge toward the market before measuring it. V10 must retain separate model-only fair lines and market lines; any market blend must be fitted and validated out-of-sample.

### P0 — Spread classifier target is not ATS cover
`prediction_models.train_models` trains `spread_cover_model` against `home_score > away_score` (home win), while its comments acknowledge that historical spread lines are unavailable. A moneyline/home-win target cannot be represented as spread-cover probability. V10 must not publish ATS probabilities until it has correctly joined historical spread lines, exact sign conventions, pushes, and closing/decision timestamps.

### P1 — Random train/test split does not represent forward prediction
`train_test_split(... random_state=42)` is used for score regressors and spread classifier. Sports data is chronological; random splits mix older and newer games across train/test and can overstate forward performance. V10 will use chronological walk-forward folds and a final untouched holdout.

### P1 — Injury feature is team-level OUT flag, not player impact
`prediction_engine.py` marks a team as having a star scorer out if any player record for that team has status `out`. This does not identify player role, minutes, usage, replacement, or confirmed availability. V10 must use player-level identity/role/minutes and uncertainty; otherwise downgrade or PASS.

### P1 — Feature quality uses proxy statistics
`feature_engineering.py` estimates possessions from score totals divided by 2.14, clamps offensive rating, and proxies 3P/FT/rebound rates from offensive rating. These are weak substitutes for possession and box-score data and may distort matchup features. V10 should prefer actual box-score/possession features and track missingness explicitly.

### P1 — Odds parsing/matching needs canonical contracts
The Odds API matcher uses partial team-name containment. The BallDontLie fallback parses the first returned market and stores the same payload as both opening and live, which cannot establish true opening-to-current movement. V10 must use canonical team IDs, event IDs, bookmaker/market keys, timestamps, and a single documented home-spread sign convention.

### P1 — Review logic is inconsistent
The review module contains multiple spread/total settlement helpers and legacy parsing paths. Some prediction extraction derives picks from predicted margin/total rather than the stored market line and chosen side. V10 needs one settlement module with explicit win/loss/push/void handling and immutable prediction snapshots.

### P2 — Model selection and calibration metrics are insufficient
Training reports accuracy and score MAE/RMSE but do not gate release on Brier score, log loss, calibration error, ROI, closing-line value, confidence intervals, or strategy-level drawdown. The calibration helper uses isotonic CV, but there is no robust time-based calibration/holdout gate in the active pipeline.

### P2 — Current output is not a unified two-way recommendation engine
The active prediction output is focused on totals. The V10 design will estimate both sides first, calculate expected value net of vig, apply a minimum edge and uncertainty gate, then recommend either side or PASS. It will not impose a systematic UNDER or underdog bias.

## V10 non-negotiable controls

1. No edits to the existing `main` branch or historical V8/V9 records.
2. V10 code, database, artifacts, feature schema, model registry, and versioning remain isolated.
3. Keep raw model fair values separate from market-implied values and market-adjusted values.
4. ATS probabilities require true historical spread labels and a consistent line sign contract.
5. Use time-ordered train/validation/test splits; no random split for release claims.
6. Store raw probabilities and calibrated probabilities separately.
7. Backtest by season, market type, odds band, edge band, and probability bucket.
8. Report sample size and uncertainty with every hit rate; never claim a target hit rate before evidence.
9. Release only if the model beats baseline/market on predeclared out-of-sample metrics and has positive expected value after vig.
10. Default to PASS when data, lineup status, odds timestamp, or model agreement is inadequate.

## Next implementation sequence

- NBA: create an isolated V10 package and tests from this audit; do not overwrite V9.
- CBA: build a separate repository/package with its own data contract, roster/import pipeline, and league-specific features.
- Football: build a separate repository/package with goal-distribution models (Dixon–Coles / bivariate Poisson), xG/team-strength features, and Asian/European market settlement.
- Run unit tests, data-contract tests, walk-forward backtests, calibration checks, and paper-trading shadow mode before enabling any live recommendation push.

## Repository limitation

The connected GitHub tools available in this session support listing, reading, branching, and writing files/commits in existing repositories, but do not expose repository creation. Therefore this branch can stage the NBA V10 work safely, but the requested three brand-new GitHub repositories cannot be created through the currently available GitHub connection. Do not claim those repositories exist until they are actually created and verified.
