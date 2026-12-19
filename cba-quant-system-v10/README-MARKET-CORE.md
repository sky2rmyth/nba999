# CBA V10 market core, Titan007 ingestion and baseline pipeline

CBA V10 is an independent CBA-only package; it imports no NBA model or market modules.

## Market and simulation core
- Additive home-handicap convention (negative = home gives points).
- Reproducible CBA score Monte Carlo.
- Full-stake quarter-line settlement by splitting .25/.75 lines into adjacent half lines.
- Push-aware two-sided no-vig edge and EV evaluation.
- Pre-event history fitting, simulation and SQLite snapshot/prediction archive.

## Titan007 page ingestion
Use app.archive_page.archive_titan007_cba_page(page_html, event_id=..., source_url=..., database_path=...).
- Captures raw page content and SHA-256 digest.
- Extracts each bookmaker's opening and live spread/total line and prices.
- Titan007 basketball signed line is preserved as raw_line; normalized home spread is -raw_line.
- Titan007 Hong Kong odds (e.g. 0.90) are converted to decimal odds (1.90) for EV calculations; the original source row is preserved.
- Direction is marked verified only when historical favorite-side ATS results on the same page corroborate the signed-line convention. Otherwise spread markets remain unverified and the pipeline skips them.
- Historical page result rows are stored separately with score, spread line, total line and result labels. They are queryable via export_market_training_rows("spread"|"total").

The historical page table supplies result labels and lines, **not historical bookmaker prices**. It can support ATS/total classification backtests but cannot establish historical betting ROI. The captured opening/live prices accumulate from the time this ingestion is run onward.

## Recommendation gate
The pipeline preserves diagnostic candidates but archives evaluated markets as NO_BET / BASELINE_HOLD.

**Release gate:** CBA historical score history and page-reported result labels are not equivalent to a full historical odds dataset. Until sufficient historical bookmaker prices, chronological out-of-sample calibration and ROI backtesting exist, the score baseline is not permitted to issue betting recommendations. No ATS/total hit-rate or ROI claim is made.

Run: python -m pytest -q from this package directory.
