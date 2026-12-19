# NBA V11 reconstructed historical market calibration (research-only)

Date: 2026-12-19  
Branch: `v11/nba-experiments`  
Model: `NBA-V11-RIDGE-ELO-EXPERIMENTAL`  
Odds source: Odds-API.io Historical Closing Odds Sample v1.1.0, CC BY 4.0 (attribution retained in the source-data audit artifact).

## What was actually reconstructed

This run rebuilds pregame predictions using the V11 production research functions and the historical event/score file, rather than reusing the older HistGradientBoosting backtest predictions.

- 963 unique NBA games in the odds artifact, from 2025-12-09 through 2026-06-14.
- Only this partial 2025-26 season segment was available; no prior NBA seasons were included.
- Recreated the 20 pregame features (rolling team form + Elo), excluding all same-timestamp games from each target's training history.
- At each target event, trained standardized Ridge home/away score models only on earlier eligible games. The production 80/20 chronological residual construction was retained.
- Generated 10,000 paired-residual score simulations per event. This is a lower simulation count than the production default of 200,000, used to make the historical reconstruction tractable.
- Matched one Bet365 closing quote per event-market; no-vig market probabilities were computed from the same two-way closing prices.
- For spread and total, calibration uses conditional win probability after excluding push outcomes. No bookmaker rows were treated as independent matches.
- Within each market, the first 70% of eligible event dates fit Platt scaling; the later 30% remained untouched for evaluation.

Eligible V11 predictions began 2026-01-13 after the required history threshold. The held-out period begins 2026-03-28 and ends 2026-06-14.

## Untouched chronological holdout

| Market | V11 eligible event-markets | Calibration train | Holdout | Raw Brier | Platt Brier | No-vig market Brier |
|---|---:|---:|---:|---:|---:|---:|
| Moneyline | 696 | 487 | 209 | 0.19860 | 0.19941 | **0.18547** |
| Spread | 708 | 495 | 213 | 0.26643 | **0.25046** | 0.25076 |
| Totals | 705 | 493 | 212 | 0.25604 | **0.24935** | 0.25006 |

| Market | Raw Log Loss | Platt Log Loss | Market Log Loss | Platt ECE (10 bins) | Market ECE |
|---|---:|---:|---:|---:|---:|
| Moneyline | 0.58023 | 0.58229 | **0.54406** | 0.05333 | 0.03790 |
| Spread | 0.73454 | 0.69407 | 0.69466 | 0.03932 | **0.03035** |
| Totals | 0.70771 | 0.69184 | 0.69326 | **0.02892** | 0.03296 |

Paired event bootstrap (3,000 resamples) for Platt Brier minus market Brier:
- Moneyline: -0.00551 to +0.03302
- Spread: -0.00219 to +0.00149
- Totals: -0.00215 to +0.00081

All three intervals cross zero. Spread and totals have slightly better Platt point estimates than the market, but the differences are not established. Moneyline Platt calibration is worse than the market on Brier and Log Loss.

## Descriptive returns (not a promotion test)

A simple highest-probability-side diagnostic pick at Bet365 closing prices produced:
- Moneyline: +2.77% flat-stake ROI; event-bootstrap 95% CI -9.48% to +15.46%.
- Spread: +0.98% ROI; CI -11.65% to +13.54%.
- Totals: +1.27% ROI; CI -11.27% to +14.72%.

Using Platt probability times the selected side's closing odds greater than 1 as a diagnostic filter:
- Moneyline: 101 bets, +14.12% ROI; 95% CI -7.03% to +36.94%.
- Spread: 1 bet only; not meaningful.
- Totals: 8 bets, +42.50% ROI; 95% CI -5.00% to +90.00%.

The filtered results are very small and noisy; the ROI intervals cross zero. They do not establish a betting edge. Picks are selected by model probability, not by a validated portfolio strategy. Closing odds are not proof that the same price was executable at the original prediction time.

## Promotion decision

**NOT PROMOTED.** Do not use these calibrators as production betting probabilities. Keep raw V11 simulation probabilities labelled as model estimates, and keep calibrated outputs as research-only diagnostics.

Reasons:
1. One partial season is not enough for robust multi-season validation.
2. Moneyline loses to the no-vig market on Brier and Log Loss.
3. Spread and totals improvements are tiny and statistically inconclusive.
4. All flat-stake ROI confidence intervals cross zero.
5. This reconstruction has no player availability, lineup, RAPM or four-factor inputs.

## Next required work

1. Add multiple seasons of licensed NBA closing and opening odds.
2. Add time-aligned official player/rotation/availability feeds and verify event/team ID joins.
3. Add repeated rolling-origin folds and cluster bootstrap across game IDs and season blocks.
4. Re-run the exact same frozen-line comparison on every market.
5. Keep the V11 production recommendation gate closed until the evidence passes.

The original licensed odds artifact remains the source of truth for the sample. This report is a V11 reconstruction on that partial sample, not a multi-season validation.
