# CBA V11 experimental research track

This branch is isolated from `v10/cba-independent`, NBA and football. No V10 production model, training artifact, archive, or daily workflow is replaced.

## Candidates added
- CBA-specific Bradley-Terry/Elo with margin-aware updates.
- Dean Oliver four factors: eFG%, TOV%, ORB%, free-throw rate.
- Chronological score-regression bake-off: Ridge, ExtraTrees, RandomForest, HistGradientBoosting.

## Data contract
Four-factor statistics require genuine CBA box-score counts. Possessions must be sourced, not inferred from points. Pregame rolling features exclude same-time and future games. The builder rejects non-CBA rows. No HoopsAPI dependency is introduced.

## Evaluation and promotion
Compare all candidates on identical chronological folds. Score MAE/RMSE are diagnostic only. Formal spread/total evaluation requires actual historical CBA lines and settled outcomes, with Brier, Log Loss, calibration, CLV and ROI reported separately. Require repeated forward-fold improvement and paired uncertainty analysis before promotion.

## Current status
Experimental code and unit tests only. No new model is active in V10 production. Historical four-factor coverage and betting-market labels remain to be established.

## V11 score-model integration

Added `run_cba_prediction_from_history_v11`, which trains standardized Ridge regressors on 20 leakage-safe pregame features (17 rolling score/form features plus home Elo, away Elo and Elo home-win probability), then passes paired chronological residuals into the existing CBA Monte Carlo and archive flow. V10's profile-based baseline remains available.

This model predicts points directly. It does not fabricate possessions, pace, four-factor data or historical market labels. Spread/total betting calibration remains unavailable; score-model improvement does not authorize betting picks.
