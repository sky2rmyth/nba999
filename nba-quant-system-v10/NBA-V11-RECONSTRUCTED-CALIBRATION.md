# NBA V11 reconstructed historical market calibration

Date: 2026-12-19  
Branch: `v11/nba-experiments`  
Model: `NBA-V11-RIDGE-ELO-EXPERIMENTAL`  
Odds source: Odds-API.io Historical Closing Odds Sample v1.1.0, CC BY 4.0.

## Reconstructed dataset and method

- 963 unique NBA games in the retained odds artifact, 2025-12-09 through 2026-06-14.
- Only a partial 2025-26 season segment is available; no earlier NBA seasons were included.
- Rebuilt 20 V11 pregame features using the production rolling-form/Elo builder.
- For every target game, only completed games strictly before its timestamp were eligible; all same-timestamp fixtures were excluded.
- At each target event, standardized Ridge home/away score models were fitted using only earlier eligible rows, with the production chronological 80/20 paired-residual construction.
- 229 early games did not meet the minimum 150 training-row threshold; 734 games had eligible V11 predictions.
- One Bet365 closing quote per event-market was used. No bookmaker rows were treated as independent games.
- 10,000 paired-residual simulations per event-market were used for this reconstruction (production default: 200,000).
- Spread and total calibration uses conditional win probability; push and split outcomes are excluded from binary calibration.
- For each market, first 70% chronological event-markets fitted Platt scaling; final 30% remained untouched.

## Untouched chronological holdout

| Market | Eligible event-markets | Train | Holdout | Raw Brier | Platt Brier | No-vig market Brier |
|---|---:|---:|---:|---:|---:|---:|
| Moneyline | 696 | 487 | 209 | 0.19759 | 0.19728 | **0.18547** |
| Spread | 708 | 495 | 213 | 0.26500 | **0.25033** | 0.25076 |
| Totals | 705 | 493 | 212 | 0.25845 | **0.24929** | 0.25006 |

| Market | Platt Log Loss | Market Log Loss | Platt ECE | Market ECE | Platt minus market Brier: event-bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|
| Moneyline | 0.57805 | **0.54406** | **0.04474** | 0.08624 | [-0.00775, +0.03155] |
| Spread | 0.69381 | 0.69466 | 0.03691 | **0.02898** | [-0.00245, +0.00175] |
| Totals | 0.69173 | 0.69326 | **0.02559** | 0.02825 | [-0.00294, +0.00140] |

The spread and totals Platt Brier point estimates are marginally better than the no-vig market, but both paired event-bootstrap intervals cross zero. Moneyline Platt Brier and Log Loss are worse than the market.

## Returns and uncertainty

Flat-stake returns for the model's highest-conditional-probability direction at Bet365 closing prices:
- Moneyline: +9.78% ROI; event-bootstrap 95% CI [-2.22%, +21.85%].
- Spread: +0.05% ROI; 95% CI [-13.28%, +12.56%].
- Totals: +0.38% ROI; 95% CI [-12.17%, +12.92%].

Diagnostic filter `Platt probability × selected closing odds > 1`:
- Moneyline: 101 bets, +21.83% ROI; 95% CI [-0.57%, +44.85%].
- Spread: 1 bet only; not meaningful.
- Totals: 20 bets, +14.00% ROI; 95% CI [-24.00%, +52.00%].

All ROI intervals cross zero. The EV-filtered results are small and noisy. Closing prices also do not prove that the same price was executable at the original prediction timestamp.

## Promotion decision

**NOT PROMOTED.** Do not use the fitted Platt parameters as production betting probabilities.

1. The sample is only part of one season.
2. Moneyline probability quality is behind the no-vig market on Brier and Log Loss.
3. Spread and totals point improvements are statistically inconclusive.
4. No market demonstrates a robust positive ROI after event-level uncertainty.
5. This run has no player availability, lineup, RAPM or four-factor inputs.

## Reproduction

The dedicated workflow downloads the retained licensed odds artifact, rebuilds V11 predictions from the historical event-score file, and uploads:
- `v11-calibration-report.json`
- `v11-calibration-input.jsonl`

Workflow: `.github/workflows/v11-nba-market-calibration.yml`  
Runner: `scripts/rebuild_v11_market_calibration.py`

The original licensed odds artifact remains the source of truth. This is a V11 reconstruction on a partial sample, not multi-season validation. No CBA or football data/calibrator is reused.
