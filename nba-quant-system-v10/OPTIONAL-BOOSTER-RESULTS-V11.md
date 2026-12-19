# NBA V11 optional booster comparison

Run: 2026-12-19 GitHub Actions `50469875364`  
Training source: committed completed-game cache; 14,407 leakage-safe pregame examples.  
Split: chronological first 80% train (11,525), final 20% holdout (2,882).  
Features: 17 rolling score features plus home Elo, away Elo and Elo home-win probability.

| Candidate | Home MAE | Away MAE |
|---|---:|---:|
| Standardized Ridge reference | **9.5957** | **9.5185** |
| XGBoost | 9.6290 | 9.5346 |
| LightGBM | 9.6799 | 9.5590 |
| 50% Ridge + 50% XGBoost | 9.5990 | **9.5124** |
| 50% Ridge + 50% LightGBM | 9.6164 | 9.5186 |

The equal-weight Ridge/XGBoost blend improves away MAE by only 0.0061 while worsening home MAE. This is a single holdout, not repeated-fold evidence. **Keep Ridge+Elo as the V11 experimental reference; do not promote either booster or blend.** These are score MAE metrics, not spread/total probabilities, betting ROI or CLV.
