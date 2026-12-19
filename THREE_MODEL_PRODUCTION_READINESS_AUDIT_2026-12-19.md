# Three-model production-readiness audit
Date: 2026-12-19
Repository: sky2rmyth/nba999
Audit branch: audit/three-model-readiness-2026-12-19

## Executive decision

No model is currently proven ready for stable real-money betting recommendations. Keep all V11 outputs in paper/research mode until market-specific, chronological, out-of-sample evidence clears a promotion gate. A successful GitHub Actions run proves that code executed; it does not prove predictive edge.

No production model code, historical records, or existing branches were changed by this audit. This branch stores the audit only.

## Architecture and execution audit

The three V11 systems are separate experiment branches in one GitHub repository:
- NBA: `v11/nba-experiments`, package `nba-quant-system-v10/`
- CBA: `v11/cba-experiments`, package `cba-quant-system-v10/`
- Football: `v11/football-experiments`, package `football-quant-system-v10/`

These are not three separate GitHub repositories. The branch names and model identifiers explicitly retain experimental status.

The default `main` branch still has the legacy `.github/workflows/predict.yml`, which runs `nba-quant-system/app.prediction_engine` and retains optional Supabase secrets/validation. It is not the V11 page-capture runner. The V11 page-capture workflows are on the three experiment branches.

### Shadow versus actual prediction

The NBA capture run on 2026-12-19 used the V11 page-capture runner:
`nba-quant-system-v10/scripts/run_prediction.py` -> `app.pipeline.run_nba_prediction_from_history` -> Ridge+Elo score model and market simulation.

The NBA production page-capture workflow run 50501216798 completed successfully. The separate NBA research workflow run 50501216854 also completed successfully and includes a distinct step named "Run NBA V11 feedback shadow learning". Therefore the game prediction itself was not produced by the shadow-learning step; it was produced by the experimental V11 Ridge+Elo pipeline. However, the model remains explicitly experimental and its outputs are marked directional-only/uncalibrated.

The CBA research test workflow 50495058595 passed. The latest inspected CBA branch runs were research/test runs; no recent CBA page-prediction run was present in the inspected first page.
The Football V11 page-prediction workflow 50499124161 and research tests 50499124110 completed successfully. These execution results do not establish market edge.

## NBA findings

### Data and model
- Score-history source: BALLDONTLIE completed games.
- Existing training metrics report 14,489 fetched games and 14,407 usable pregame rows, 17 legacy score features, and no historical market labels in that score-training dataset.
- V11 live pipeline fits Ridge score models with Elo features from pregame history and simulates the resulting score distribution.
- The optional player-data work is not yet integrated into V11 training/inference. The 2025-26 NBA.com acquisition attempt timed out; no player/rotation files were produced. RAPM and player availability therefore are not active production features.
- The NBA pipeline explicitly stores `decision: NO_BET`, `DIRECTIONAL_LEAN_ONLY`, and `DIRECTIONAL_FORECASTS_UNCALIBRATED_FOR_BETTING` because score history alone does not supply historical ATS/total labels and betting calibration.

### Market validation
The V11 reconstructed market report uses 963 historical NBA events from a partial 2025-26 window and one Bet365 closing quote per event-market. Untouched test sizes are 209 moneyline, 213 spread, and 212 total.
- Moneyline raw Brier 0.19759 versus no-vig market 0.18547; model is worse.
- Spread calibrated Brier 0.25033 versus market 0.25076; effectively similar, with ROI 0.05% and 95% event-bootstrap interval [-13.28%, +12.56%].
- Total calibrated Brier 0.24929 versus market 0.25006; marginal point difference, with ROI 0.38% and 95% interval [-12.17%, +12.92%].
- All three market outputs remain research-only/not promoted. Evidence does not establish a repeatable edge.

### NBA verdict
Keep the score model as a research baseline. Do not advertise its simulated cover/total probabilities as validated betting probabilities. Main blockers: limited odds history, no player/lineup/RAPM integration, incomplete market-sign verification, and no statistically established ROI advantage.

## CBA findings

### Data and model
- Score-history metrics report 5,406 fetched games and 5,341 usable pregame rows; 17 score features; no historical market labels.
- Final holdout score MAE is about 10.32 home points and 10.38 away points.
- CBA V11 market audit finds 44 observations, all from one upcoming fixture, plus 10 head-to-head result rows for the same two teams. These are not independent league-wide event samples.
- No broad, verified historical CBA odds-plus-results dataset is present. The free-data review says the potential HoopsAPI route has a 10-request/day free tier, while bulk historical seasons are paid and internal training/retention terms require confirmation.
- Player box-score and four-factor importers exist, but broad verified player box-score/possession data has not been ingested.
- CBA V11 pipeline explicitly blocks betting recommendations and stores `NO_BET` / directional-only because historical spread/total labels and out-of-sample calibration are absent.
- The 2026-12-19 V11.1 note explicitly says feedback was ingested but model retraining and promotion were not completed. Three recent games are diagnostic only and must not be used to fit weights/calibrators.

### CBA verdict
The model may be useful as a score-direction experiment, but its market hit rate is not measurable from the available data. The priority is to acquire a compliant, sufficiently broad event-level odds/result sample and validated player box scores; do not claim CBA betting readiness.

## Football findings

### Baseline model
- V10.2 uses 10,610 OpenFootball CC0 results across five leagues and expanding chronological walk-forward testing from 2023-07-01, excluding all same-day results from pre-match history.
- On 5,027 test matches: 1X2 maximum-probability direction hit rate 52.79%; fixed Over/Under 2.5 hit rate 57.79%; BTTS 55.34%.
- The 2.5-goal result is a fixed threshold, not a per-match bookmaker line. The CC0 score dataset has no historical Asian handicap or executable odds, so these figures are not AH/OU market betting results and do not establish ROI or CLV.

### V11 market validation
The reconstructed V11 EPL sample uses 2,253 historical results and 231 unique fixtures with licensed Bet365 closing odds. Untouched holdout sizes are 70 1X2, 51 Asian handicap, and 56 totals.
- 1X2 raw Brier 0.22247 versus market 0.20962; model ROI -21.85% (95% CI [-42.85%, -1.53%]).
- Asian handicap calibrated Brier 0.25471 versus market 0.25293; ROI -1.81% (95% CI [-28.28%, +25.05%]).
- Totals calibrated Brier 0.25413 versus market 0.24859; ROI -5.13% (95% CI [-29.42%, +19.46%]).
- Model probabilities are worse than the no-vig market on Brier across all three markets in this holdout. V11 is explicitly NOT PROMOTED.

### Football verdict
Retain V10.2 as a transparent score-probability baseline, not a betting model. Keep V11 time-decayed bivariate-Poisson as research-only. Expand multi-season odds-linked event coverage and run multi-competition walk-forward tests before considering promotion.

## Why test passes are not enough

The inspected Actions runs show that unit/integration tests and page-capture/archive jobs can pass. Tests verify code contracts and execution paths; they do not validate hit rate, calibration, closing-line value, or positive ROI. Likewise, 200,000 Monte Carlo draws reduce simulation noise but cannot repair biased inputs, weak score forecasts, wrong handicap signs, or absent market labels.

## Required release gates (all three sports, separately)

1. Keep sport-specific datasets, code, model artifacts, calibrators, settlement rules, and thresholds isolated.
2. One canonical row per unique event-market and frozen decision-time price; preserve bookmaker, line, timestamp, opening/current/closing distinction, and raw/normalized handicap sign.
3. Use strict chronological rolling-origin folds, with all quotes for one event kept in the same fold; reserve an untouched final holdout.
4. Compare score/market model and calibrated probabilities against same-event no-vig market probabilities. Report Brier, log loss, ECE, reliability buckets, and paired event-cluster bootstrap intervals.
5. Settle pushes, quarter-lines, voids, half-wins and half-losses correctly; report flat-stake ROI, CLV, drawdown and confidence intervals at executable prices.
6. Report results by market, league/competition, season, odds band, edge band and probability bucket. Do not hide losing segments in aggregate averages.
7. Do not promote based on a single good fold, a small sample, a high Monte Carlo count, unit-test success, or retrospective hand-tuned thresholds.
8. Candidate promotion requires repeated forward-fold improvement over both incumbent and no-vig market baseline, robust uncertainty bounds, and a final untouched holdout. Until then, label output research/paper-only and keep betting decision at NO_BET.

## Immediate work order

P0 — Freeze model promotion and correct all status labels so "prediction workflow succeeded" cannot be confused with "model validated".
P1 — Build a per-sport data inventory and event-market settlement audit; identify every usable unique event, market, line, timestamp, price, final score and source licence.
P2 — Rebuild each market target separately: NBA/CBA moneyline, spread, total; football 1X2, Asian handicap and totals. No proxy target may stand in for ATS/AH cover.
P3 — Compare robust baselines first (no-vig market, Elo/rolling ratings, pace-efficiency for basketball, Dixon-Coles/bivariate Poisson for football) before testing XGBoost/LightGBM or ensembles.
P4 — Train and calibrate only on chronological folds; retain shadow mode as a separate challenger lane. Shadow outputs must never be represented as production results.
P5 — Publish a signed-off model card per sport/market with sample counts, holdout metrics, ROI/CLV intervals, known gaps and promotion decision.

## Audit evidence links

- NBA V11 production run: https://github.com/sky2rmyth/nba999/actions/runs/50501216798
- NBA V11 research tests/bakeoff: https://github.com/sky2rmyth/nba999/actions/runs/50501216854
- CBA V11 research tests/bakeoff: https://github.com/sky2rmyth/nba999/actions/runs/50495058595
- Football V11 production run: https://github.com/sky2rmyth/nba999/actions/runs/50499124161
- Football V11 research tests: https://github.com/sky2rmyth/nba999/actions/runs/50499124110
- NBA V11 calibration report: https://github.com/sky2rmyth/nba999/blob/v11/nba-experiments/nba-quant-system-v10/data/training/v11-calibration-report.json
- CBA calibration blocker: https://github.com/sky2rmyth/nba999/blob/v11/cba-experiments/cba-quant-system-v10/CBA-V11-CALIBRATION-BLOCKER.md
- Football V11 calibration report: https://github.com/sky2rmyth/nba999/blob/v11/football-experiments/football-quant-system-v10/data/training/v11-calibration-report.json


## Additional archive and settlement-integrity findings

A follow-up inspection of the committed settlement ledgers found:
- NBA: 8 settlement rows, 6 losses and 2 wins; zero rows contain a usable probability observation, and zero are eligible for production calibration.
- CBA: 4 settlement rows, 3 wins and 1 loss; zero probability observations and zero production-calibration-eligible rows.
- Football: 25 settlement events, 17 unique prediction IDs, 12 wins, 11 losses and 2 half-losses; 11 rows contain probability fields, but zero are marked production-calibration-eligible. These are diagnostic/manual observations, not a validated V11 production probability sample.
- NBA prediction ledger integrity audit found 6 source rows but only 4 unique ledger event IDs; two identical duplicate rows (729033 spread and total) are preserved in the source ledger. Consumers must use the canonical projection or deduplicate by ledger_event_id.

This confirms that the recent settled predictions cannot be used to claim production model hit rate or fit probability calibration as if they were validated model outputs. The outcomes remain valuable for error analysis and settlement QA, but must stay out of pregame feature training.

## Data-inventory implication

- NBA market-history `historical-results.jsonl` is empty; recent page observations are not a substitute for historical settled market labels. The separate licensed 2025-26 odds reconstruction is the only currently inspected market-linked evaluation sample.
- CBA market observations remain concentrated in one fixture; historical results are repeated head-to-head rows rather than a league sample.
- Football has a useful licensed closing-odds reconstruction for one competition, but the ordinary market-history ledger and settlement feedback pool still do not supply a multi-season, multi-competition market-linked production training set.
