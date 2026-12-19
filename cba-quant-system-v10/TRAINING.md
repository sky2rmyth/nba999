# CBA V10 historical training

Run **Actions → CBA Historical Training → Run workflow** on branch `v10/cba-independent`.

The workflow downloads completed CBA games from the BALLDONTLIE CBA games endpoint, builds strictly pregame rolling-form features (last 5/10 games, points for/against, win rate and rest), performs expanding-window validation plus a final chronological holdout, and trains home/away score regressors. NBA data and model files are never imported.

Outputs: `data/training/games.jsonl`, `models/score_model.joblib`, and `models/training_metrics.json`.

This first stage predicts team scores only. It does **not** claim calibrated spread-cover or over/under probabilities. Those require historical CBA bookmaker lines captured at a known pregame timestamp, consistent home-spread signs, and win/loss/push settlement labels. The free CBA games endpoint supplies scores; full team/player stats may require higher API access.

Required Actions secret: `BALLDONTLIE_API_KEY` or league-specific `BALLDONTLIE_CBA_API_KEY`. Initial backfill covers season start years 2015–2026. This run has not been executed merely by committing the workflow; model metrics appear only after a successful Actions run.
