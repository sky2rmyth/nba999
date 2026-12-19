# CBA V11 optional booster comparison

Run: 2026-12-19 GitHub Actions `50469880754`  
Training source: committed completed-game cache; 5,341 leakage-safe pregame examples.  
Split: chronological first 80% train (4,272), final 20% holdout (1,069).  
Features: 17 rolling score features plus home Elo, away Elo and Elo home-win probability.

| Candidate | Home MAE | Away MAE |
|---|---:|---:|
| Standardized Ridge reference | **9.3149** | **9.3965** |
| XGBoost | 9.7064 | 10.0237 |
| LightGBM | 9.9421 | 10.1122 |
| 50% Ridge + 50% XGBoost | 9.3907 | 9.6353 |
| 50% Ridge + 50% LightGBM | 9.4782 | 9.6496 |

Ridge outperforms both boosters and both simple blends on both sides. **Do not promote XGBoost, LightGBM or these 50:50 blends for CBA.** These are score MAE metrics only, not spread/total calibration, ROI or CLV.
