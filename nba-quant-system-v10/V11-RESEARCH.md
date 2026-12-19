# NBA V11 experimental research track

This branch is isolated from `v10/nba-independent`. No V10 prediction pipeline, model artifact, archive, or daily workflow is replaced.

## Candidates added
- Bradley-Terry/Elo with margin-aware updates.
- Dean Oliver four factors: eFG%, TOV%, ORB%, free-throw rate.
- Ridge RAPM candidate for future stint-level player-on-court data.
- Chronological score-regression bake-off: Ridge, ExtraTrees, RandomForest, HistGradientBoosting.

## Data contract
All feature rows must be available strictly before tip-off. Four-factor inputs must be genuine completed box-score counts. RAPM requires real stint-level lineup matrices and adjusted net-point outcomes; the function does not manufacture player data. Injury/availability and player-minute projections are not included until a free, reproducible, timestamped source is verified.

## Evaluation and promotion
Use identical chronological folds for all candidates. Compare home/away score MAE and RMSE, then separately evaluate moneyline probabilities, actual spread/total lines, Brier, Log Loss, calibration, CLV and ROI when those labels exist. Score prediction improvements alone do not qualify a model for ATS or totals production.

A candidate is not promoted on a single holdout or a claimed headline win rate. Require repeated forward-fold improvement and paired uncertainty analysis. No fixed home/away, favorite/dog, over/under bias is permitted.

## Current status
Experimental code and unit tests only. No new model is active in V10 production.

## V11 score-model integration

The V11 branch's history-driven NBA pipeline now uses standardized Ridge regression with 20 pregame features: the original 17 rolling score/form features plus home Elo, away Elo and Bradley-Terry home-win probability. The live feature builder uses the same contract and excludes same-time/future games. V10 remains untouched.

This is a score-forecast model integration only. The pipeline continues to block formal spread/total betting recommendations until historical market labels and probability calibration are available.


## First NBA V11 score-model comparison (2026-12-19)

Using 14,407 leakage-safe pregame examples, an 80/20 chronological holdout and three expanding forward folds:
- HistGradientBoosting holdout MAE: home 9.6813, away 9.5890.
- Standardized Ridge + Elo holdout MAE: home 9.5957, away 9.5185.
- Ridge + Elo is the lowest-MAE model in all three forward folds for the combined home/away score metric.
- Paired bootstrap 95% CI for Ridge-minus-HistGradientBoosting absolute error: home [-0.1411, -0.0349], away [-0.1269, -0.0130].
- Elo augmentation versus 17-feature Ridge reduces holdout MAE: home 9.6909 -> 9.5957; away 9.6008 -> 9.5185.

The validated score-model candidate is now wired into the isolated NBA V11 history pipeline. This is a score-forecast improvement only; no historical spread/total market labels exist in the training set, so it does not establish ATS/OU accuracy, ROI or betting edge. Formal market recommendations remain gated.
