# NBA V10 market core and baseline pipeline

NBA V10 now has:
- Additive home-handicap convention (negative = home gives points), with explicit page-direction verification.
- Reproducible score Monte Carlo for spread and totals.
- Full-stake quarter-line settlement by splitting .25/.75 lines into adjacent half lines.
- Push-aware two-sided no-vig edge and EV evaluation.
- Chronological pre-tip feature construction, score-model fitting, simulation and SQLite snapshot/prediction archive.

The end-to-end pipeline is app.pipeline.run_nba_prediction_from_history. It strictly excludes incomplete and same-time/future games from the pregame feature set. It archives diagnostic candidates as NO_BET / BASELINE_HOLD.

**Release gate:** available historical labels are final scores only. Historical spread/total odds and out-of-sample betting calibration are still missing, so this score baseline is not permitted to issue betting recommendations and no ATS/total hit-rate or ROI claim is made.

Run: python -m pytest -q from this package directory.
