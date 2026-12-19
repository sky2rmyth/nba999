# Football V11 — licensed historical odds sample audit

Run: GitHub Actions `50470182954`  
Source: Odds-API.io Historical Closing Odds Sample v1.1.0, CC BY 4.0  
Attribution: Closing odds data from Odds-API.io, licensed under CC BY 4.0.

## Coverage
- 231 English Premier League matches, 8 Dec 2025 through 24 May 2026.
- 5,151 bookmaker-market rows from 10 bookmakers.
- ML 2,220 rows; Asian handicap 1,066; totals 1,865.
- Zero duplicate event/bookmaker/market keys, invalid/missing prices or missing lines.
- Closing odds only; no opening or intraday line movement. No CBA data.

## Market-favourite baseline (not a model)
The audit settles the shortest-price side per bookmaker and market using the published full-time score and exact published line. Quarter Asian lines split the stake. Across all bookmaker rows:
- 1X2: 46.35% decisive hit rate, -14.82% flat-stake ROI.
- Asian handicap: 48.43% decisive hit rate, -8.54% ROI.
- Totals: 58.68% decisive hit rate, +3.78% ROI.

This is a descriptive favourite baseline, not an independent model prediction. Multiple bookmaker rows for the same match are correlated. The 231 events are the effective event sample, not 5,151 independent matches. The positive totals point estimate is not a proven edge and needs event-level uncertainty intervals and more seasons.

## V11 status — reconstructed market validation completed

The V11 time-decayed attack/defence + bivariate-Poisson model has now been reconstructed on these 231 fixtures using the 2,253-row bundled OpenFootball CC0 history, with all target-day results excluded. A single Bet365 closing quote per event-market was used, and Platt calibration was fitted on the first 70% of chronological events before scoring the later 30%.

See [FOOTBALL-V11-RECONSTRUCTED-CALIBRATION.md](FOOTBALL-V11-RECONSTRUCTED-CALIBRATION.md) for full Brier, Log Loss, ECE, event-bootstrap uncertainty and returns.

**Promotion remains blocked.** The no-vig market beats Platt calibration on Brier and Log Loss in all three markets in this holdout. All paired Brier confidence intervals cross zero; 1X2 ROI is negative, and Asian handicap/totals ROI is inconclusive. This is research-only, one competition, closing odds only, and not a validated betting edge.
