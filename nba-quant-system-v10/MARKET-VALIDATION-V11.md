> **Important scope note (2026-12-19):** This file documents the earlier licensed-sample audit using the HistGradientBoosting score baseline. It is **not** a V11 Ridge+Elo calibration result. The reproducible V11 reconstruction and current promotion decision are in [NBA-V11-RECONSTRUCTED-CALIBRATION.md](NBA-V11-RECONSTRUCTED-CALIBRATION.md). Do not transfer this file's calibrator or metrics to V11.

# NBA V11 — real historical market validation (first licensed sample)

Run: GitHub Actions `50469459801`  
Artifact: `nba-v11-market-validation-50469459801`  
Source: Odds-API.io Historical Closing Odds Sample v1.1.0, CC BY 4.0  
Attribution: Closing odds data from Odds-API.io, licensed under CC BY 4.0.

## Verified data coverage
- 963 NBA events, 9 Dec 2025 through 14 Jun 2026.
- 23,047 bookmaker-market rows from 10 bookmakers.
- Moneyline 8,290 rows; spread 7,459; totals 7,298.
- Zero duplicate event/bookmaker/market keys, zero missing prices and zero missing spread/total lines.
- The sample has closing odds only, no opening/intraday prices. It is a partial second-half 2025-26 sample, not a multi-season history.
- The sample contains no CBA games.

## Strict chronological score-model backtest
The existing free-odds backtest uses the 17-feature HistGradientBoosting score baseline, trained only before 9 Dec 2025 (13,040 training rows; 2,618 chronological validation residual pairs). All games on the same UTC date are predicted before any result from that date updates team history. It is not the V11 Ridge+Elo model, does not include player availability or lineup data, and does not use the production recommendation gate.

Across bookmaker rows, model-selected flat-stake ROI was:
- Moneyline: -10.44% (8,290 rows).
- Spread: -8.52% (7,459 rows).
- Totals: -9.27% (7,298 rows).

The shortest-price market-favourite baseline was -5.53%, -5.02% and -6.62% respectively. Bookmaker rows for the same event are correlated; these row counts are not independent event sample sizes.

## Probability calibration: Bet365, unique event-market rows
Platt scaling was fitted on the first half of unique event dates and evaluated on the untouched second half. The market benchmark is the two-way no-vig probability derived from the same closing prices. Brier, Log Loss and ECE are conditional on non-push outcomes; ROI includes pushes and uses flat 1-unit stakes.

| Market | Train / test | Raw model Brier | Calibrated Brier | No-vig market Brier | Calibrated model ROI | ROI 95% bootstrap CI |
|---|---:|---:|---:|---:|---:|---:|
| ML | 569 / 350 | 0.2003 | 0.2314 | **0.1714** | -14.31% | [-29.74%, +2.24%] |
| Spread | 574 / 355 | 0.2787 | **0.2484** | 0.2505 | +7.99% | [-2.32%, +17.81%] |
| Totals | 569 / 355 | 0.2695 | 0.2541 | **0.2500** | +2.00% | [-8.17%, +11.63%] |

Further:
- ML: no-vig market Log Loss 0.5139 vs calibrated model 0.6545. Calibration reduced ECE slightly but worsened Brier and Log Loss.
- Spread: calibrated model Log Loss 0.6902 vs no-vig market 0.6941; calibrated ECE 0.0556 vs market 0.0677. The point estimate is slightly better, but the ROI confidence interval crosses zero.
- Totals: no-vig market Log Loss 0.6932 vs calibrated model 0.7018; market ECE 0.0369 vs calibrated model 0.0777. The calibration did not beat the market benchmark.
- All three flat-stake ROI bootstrap intervals cross zero. This is not evidence of a statistically established betting edge.

## Promotion decision
**Do not promote the calibrator or score model to betting recommendations.** Keep the model outputs as research diagnostics. A spread result is a promising point estimate, not a validated edge. Require more seasons, event-level paired comparisons, repeated rolling-origin folds, bookmaker-clustered uncertainty, and the V11 Ridge+Elo + player/lineup feature model to pass the same frozen-market protocol before promotion.

## Next required data
1. Extend NBA odds history across multiple seasons with explicit licenses and opening/closing timestamps.
2. Align stable event IDs/team names between odds and NBA.com game/player/rotation feeds.
3. Run V11 Ridge+Elo and optional booster candidates against the exact same events and frozen lines.
4. For CBA, no licensed free historical odds sample has yet been verified. Prospective snapshots are accumulated; third-party CBA odds files with no explicit license are not ingested.
