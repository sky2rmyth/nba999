# NBA V10 free-odds backtest findings

Updated: 2026-12-19

## Data

- Source: Odds-API.io Historical Closing Odds Sample v1.1.0, CC BY 4.0.
- Scope: 963 NBA events, 23,047 bookmaker-market rows, 9 Dec 2025–14 Jun 2026.
- Markets: moneyline, main spread and main total.
- Bookmaker coverage: 10 providers in the source; Bet365 has the most complete single-book coverage for all three markets.
- Closing odds only; no opening lines, injuries or lineup snapshots.

## First out-of-time score-model-to-market test

The score model was trained only on completed games before 9 Dec 2025 (13,040 usable pregame rows). The 2025-26 sample was processed chronologically: every game on a UTC date was predicted before that date's results updated team form. Each event used 20,000 paired residual simulations.

Bet365-only results (one event/market row, avoiding cross-book duplicate weighting):

| Market | Raw model hit rate | Raw model flat-stake ROI | Shortest-price baseline hit rate | Baseline ROI |
|---|---:|---:|---:|---:|
| Moneyline | 32.29% | -14.26% | 73.14% | -3.51% |
| Spread | 50.28% | -4.34% | 51.98% | -1.58% |
| Totals | 48.30% | -8.17% | 53.69% | +2.00% |

## Chronological probability calibration experiment

Platt calibration used 9 Dec 2025–9 Mar 2026 and was evaluated only on 10 Mar–14 Jun 2026. Bet365 only.

| Market | Calibration rows | Test rows | Raw Brier | Calibrated Brier | Calibrated hit rate | Calibrated ROI |
|---|---:|---:|---:|---:|---:|---:|
| Moneyline | 569 | 350 | 0.2003 | 0.2314 | 32.00% | -14.31% |
| Spread | 574 | 355 | 0.2787 | 0.2484 | 56.78% | +7.99% |
| Totals | 569 | 355 | 0.2695 | 0.2541 | 53.24% | +2.00% |

A simple event-level bootstrap 95% interval for calibrated ROI was:
- Moneyline: -29.48% to +1.83%.
- Spread: -1.87% to +17.79%.
- Totals: -7.89% to +11.72%.

The ROI intervals cross zero in all markets. The spread calibration slope is negative, indicating the raw spread probabilities are poorly oriented/calibrated. The totals calibrated selection matches the shortest-price baseline on this test segment. These are not production-grade results.

## Decision

- Do not deploy the current NBA score model as a betting recommendation model.
- Do not promote the apparent spread ROI as a proven edge; its sample interval includes zero.
- Moneyline needs a substantial rebuild. Spread needs sign/feature/calibration diagnostics. Totals needs stronger pace and scoring-distribution features.
- Keep the recommendation gate closed until independent rolling tests show stable probability quality, positive event-level ROI and adequate sample size.
