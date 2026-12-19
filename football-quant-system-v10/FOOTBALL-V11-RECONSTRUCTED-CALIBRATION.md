# Football V11 reconstructed historical market calibration

Date: 2026-12-19  
Branch: `v11/football-experiments`  
Model: `FOOTBALL-V11-TIME-DECAY-BIVARIATE-POISSON`  
Competition: English Premier League (`ENG_PL`)

## Reconstructed dataset

- 2,253 historical EPL results from bundled OpenFootball CC0 data.
- 231 unique fixtures with licensed historical closing odds, 8 Dec 2025–24 May 2026.
- 664 Bet365 event-market closing quotes.
- One Bet365 quote per event-market; no bookmaker-row pseudo-replication.
- The model uses the production V11 180-day time-decayed attack/defence fitter, eight-game shrinkage, 5% shared bivariate-Poisson component and 12-goal score grid.
- For each target fixture, all bundled results from its calendar day and later are excluded from the pre-match history.
- Probabilities are calculated directly from the V11 score matrix, avoiding Monte Carlo sampling noise.
- Each market is calibrated separately with first 70% chronological training events and untouched later 30%.
- For Asian handicap/totals, quarter lines are split correctly; push and half-win/half-loss outcomes are excluded from binary calibration.

## Untouched chronological holdout

| Market | Eligible binary event-markets | Train | Holdout | Raw Brier | Platt Brier | No-vig market Brier |
|---|---:|---:|---:|---:|---:|---:|
| 1X2 | 231 | 161 | 70 | **0.22247** | 0.22647 | **0.20962** |
| Asian handicap | 168 | 117 | 51 | 0.26046 | 0.25471 | **0.25293** |
| Totals | 186 | 130 | 56 | **0.24601** | 0.25413 | **0.24859** |

| Market | Platt Log Loss | Market Log Loss | Platt ECE | Market ECE | Platt minus market Brier: event bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|
| 1X2 | 0.64519 | **0.60709** | 0.07834 | 0.08198 | [-0.01094, +0.04219] |
| Asian handicap | 0.70263 | **0.69900** | 0.06107 | **0.04888** | [-0.01513, +0.01809] |
| Totals | 0.70152 | **0.69032** | 0.12232 | **0.07410** | [-0.02578, +0.03685] |

## Returns and uncertainty

Flat-stake returns for the model's highest-conditional-probability direction at Bet365 closing odds:
- 1X2: -21.85% ROI; event-bootstrap 95% CI [-42.85%, -1.53%].
- Asian handicap: -1.81% ROI; 95% CI [-28.28%, +25.05%].
- Totals: -5.13% ROI; 95% CI [-29.42%, +19.46%].

Platt probability × selected closing odds greater than 1 diagnostic:
- 1X2: 9 bets, -34.72% ROI; 95% CI [-100%, +62.50%].
- Asian handicap: 1 bet; not statistically meaningful.
- Totals: 1 bet; not statistically meaningful.

The 1X2 model's selected-side ROI is negative on this holdout. The other two markets have very wide intervals. No market demonstrates a validated positive edge.

## Promotion decision

**NOT PROMOTED.** Do not use the fitted Platt parameters as production betting probabilities.

The no-vig market is better than Platt calibration on Brier and Log Loss in all three markets. Event-bootstrap Brier differences cross zero, and the ROI evidence is weak or negative. This is one competition and a limited closing-odds window; it does not replace multi-season, multi-competition rolling-origin validation or opening-price replay.

## Reproduction

The dedicated GitHub Actions workflow downloads the retained licensed odds artifact, rebuilds the V11 forecasts from the bundled CC0 history, and uploads:
- `v11-calibration-report.json`
- `v11-calibration-input.jsonl`

Workflow: `.github/workflows/v11-football-market-calibration.yml`  
Runner: `scripts/rebuild_v11_market_calibration.py`

No NBA or CBA data/calibrator is reused.
