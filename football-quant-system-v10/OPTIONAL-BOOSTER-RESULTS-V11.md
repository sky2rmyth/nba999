# Football V11 optional booster comparison

Run: 2026-12-19 GitHub Actions `50470008754`  
Source: OpenFootball CC0 result files, four competitions/season files included in the V11 research dataset.  
Examples: 10,141 leakage-safe match examples. Chronological 80/20 split: 8,112 train, 2,029 holdout.  
Features: competition-local 5/10-match goal form, Elo and home advantage.

| Candidate | Home goals MAE | Away goals MAE |
|---|---:|---:|
| Ridge reference | **0.91828** | 0.82489 |
| XGBoost | 0.92238 | 0.82537 |
| LightGBM | 0.92525 | 0.83038 |
| 50% Ridge + 50% XGBoost | 0.91856 | **0.82390** |
| 50% Ridge + 50% LightGBM | 0.91955 | 0.82559 |

Ridge remains best for home-goal MAE. The Ridge/XGBoost away-goal improvement is only 0.0010 and is a single holdout point estimate. None of the boosters or blends has passed repeated forward-fold uncertainty testing or probability calibration against real historical odds. **Do not promote them.** These are goal MAE metrics, not 1X2/Asian handicap/total-market ROI.
