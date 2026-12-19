# Football V11 experimental research track

This branch is isolated from `v10/football-independent`, NBA and CBA. V10.2 remains the baseline and production reference.

## Candidates added
- Time-decayed attack/defence strengths with a configurable half-life.
- Dynamic expected-goal rates with sample-size shrinkage.
- Bivariate Poisson score matrix with a shared scoring component.

## Data contract
Only verified football results strictly before the target kickoff are admitted. Same-time and future rows are excluded. Team/competition identity must be canonical. The current public-domain OpenFootball results do not include historical Asian-handicap and bookmaker total lines, so this module cannot claim ATS/OU betting performance.

## Evaluation and promotion
Compare against the current Dixon-Coles/Poisson baseline on identical expanding walk-forward dates, by competition and season. Report 1X2 Brier, Log Loss, RPS and calibration. For actual totals/AH, require the frozen line and odds at prediction time, settlement-aware quarter-line outcomes, CLV and ROI. Tune half-life and shared Poisson component only inside training folds, never on the final holdout.

## Current status
Experimental code and unit tests only. V10.2 remains unchanged.


## First V11 paired walk-forward result (2026-12-19)

On the same 5,027 out-of-time matches (five leagues, test start 2023-07-01), the 180-day time-decay + bivariate-Poisson candidate produced:
- 1X2 accuracy: 53.27% vs V10 baseline 52.79%.
- Brier: 0.58189 vs 0.58434.
- Log Loss: 0.97786 vs 0.98101.
- Paired bootstrap 95% CI for candidate-minus-baseline Log Loss: **[-0.00813, +0.00178]**, crossing zero.

The candidate improved aggregate point estimates, but the paired interval does not establish a statistically reliable improvement. Effects also vary by league and calendar year. Therefore it is **not promoted** and V10.2 remains the production reference. This experiment evaluates 1X2 score-derived probabilities only; it does not validate Asian handicap, actual bookmaker totals, ROI or CLV.
