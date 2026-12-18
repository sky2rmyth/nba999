# Football V10 market core, baseline pipeline and archive interface

Football V10 remains independent from NBA and CBA.

## Prediction core
- Asian handicap, 1X2, totals and BTTS market evaluation.
- Dixon-Coles corrected Poisson score-grid simulation.
- Validated Asian quarter-line splitting into adjacent half lines, including half-win/half-loss/push settlement.
- Competition-specific pre-kickoff history fitting, market snapshot, simulation and SQLite archive through app.pipeline.

## Structured page archive
Use app.archive_page.archive_football_snapshot(snapshot_payload, database_path=..., raw_page_content=...).
- Stores the immutable source-page snapshot and raw-content SHA-256.
- Persists bookmaker-level opening/live/closing observations for 1X2, Asian handicap, totals and BTTS.
- Preserves source company, raw line, normalized line, prices, source row and direction-verification status.
- Stores page-reported historical scores and market-result labels in a separate queryable table.

This is the normalized archive interface. A source-specific football HTML adapter still needs to be validated against an actual opened football analysis page before it can be described as automatic Titan007 extraction. Do not infer bookmaker odds from result labels or summaries.

## Recommendation gate
The pipeline retains each model-side candidate for later analysis but records markets as NO_BET / BASELINE_HOLD while odds-label calibration is unavailable.

**Release gate:** historical match scores and goal rates alone do not calibrate betting probabilities. Historical 1X2, Asian handicap and totals bookmaker odds, plus chronological out-of-sample calibration/backtesting, are required before recommendations can be enabled. No betting hit-rate or ROI claim is made.

Run: python -m pytest -q from this package directory.
