# NBA V10 market core, Titan007 ingestion and baseline pipeline

NBA V10 remains isolated from CBA and football model code.

## Prediction and settlement core
- Additive home-handicap convention (negative = home gives points), with explicit page-direction verification.
- Reproducible score Monte Carlo for spread and totals.
- Full-stake quarter-line settlement by splitting .25/.75 lines into adjacent half lines.
- Push-aware two-sided no-vig edge and EV evaluation.
- Chronological pre-tip feature construction, score-model fitting, simulation and SQLite snapshot/prediction archive through app.pipeline.run_nba_prediction_from_history.

## Titan007 page ingestion
Use app.archive_page.archive_titan007_nba_page(page_html, event_id=..., source_url=..., database_path=...).
- Captures raw page content and SHA-256 digest.
- Extracts each bookmaker's opening and live spread/total lines and prices.
- Preserves the source signed line; normalized home spread is -raw_line.
- Converts Titan007 Hong Kong odds (e.g. 0.90) into decimal odds (1.90); original page row remains archived.
- Marks spread direction verified only when historical favorite-side ATS outcomes corroborate the sign convention.
- Archives historical scores, spread/total lines and result labels into queryable tables; export via export_market_training_rows("spread"|"total").

Historical results and lines are not historical bookmaker prices. They support market-outcome labels, not ROI calculation. Opening/live prices collected by the parser accumulate from the time ingestion is run onward.

## Recommendation gate
The end-to-end score baseline strictly excludes incomplete and same-time/future games from pregame features. It archives diagnostic candidates as NO_BET / BASELINE_HOLD.

**Release gate:** available historical labels are final scores and page-reported line/result records. Historical bookmaker odds and out-of-sample betting calibration remain incomplete, so the model is not permitted to issue betting recommendations and no ATS/total hit-rate or ROI claim is made.

Run: python -m pytest -q from this package directory.
