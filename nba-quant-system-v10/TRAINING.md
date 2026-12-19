# NBA V10 historical training

Run **Actions → NBA Historical Training → Run workflow** on branch `v10/nba-independent`.

The workflow downloads completed NBA games from the BALLDONTLIE games endpoint, builds strictly pregame rolling-form features (last 5/10 games, points for/against, win rate and rest), performs expanding-window validation plus a final chronological holdout, and trains home/away score regressors.

Outputs: `data/training/games.jsonl`, `models/score_model.joblib`, and `models/training_metrics.json`.

This first stage predicts team scores only. It does **not** claim calibrated spread-cover or over/under probabilities. Those require historical bookmaker lines captured at a known pregame timestamp, consistent home-spread signs, and win/loss/push settlement labels.

Required Actions secret: `BALLDONTLIE_API_KEY`. Initial backfill covers season start years 2015–2026. This run has not been executed merely by committing the workflow; model metrics appear only after a successful Actions run.
