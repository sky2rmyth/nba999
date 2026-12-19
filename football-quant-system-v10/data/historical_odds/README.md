# Free historical closing-odds sample

## Source and permission

- Dataset: [Odds-API.io Historical Closing Odds Sample](https://huggingface.co/datasets/odds-api-io/historical-closing-odds-sample)
- Version: 1.1.0 (9 December 2026)
- License: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Required attribution: "Closing odds data from Odds-API.io, licensed under CC BY 4.0."
- Importer: `app/acquire_free_odds_sample.py`
- Audit: `app/audit_free_odds_baseline.py`
- Automated workflow: `.github/workflows/football-v10-free-odds.yml`

## Scope

This branch imports only English Premier League rows from the public sample. The full source sample contains 2,123 events across EPL, NBA and NHL, with 46,254 bookmaker-market rows. It is a partial 2025-26 sample (8 December 2025 to 15 June 2026), not a complete archive.

The source has closing prices from up to 10 bookmakers for ML, main spread/Asian handicap and main totals. It does not include opening prices or a full line-movement history. The NBA ML/spread/totals results include overtime; EPL 1X2 is settled after 90 minutes plus stoppage time.

## Reproducibility and validation

The workflow downloads the source CSV files, license and SHA256SUMS directly from the dataset repository, verifies checksums where listed, filters this sport, validates decimal prices and required lines, rejects duplicate event/bookmaker/market keys, and stores a source manifest. It also generates a descriptive market-favourite baseline report with quarter-line settlement.

Artifacts are retained in GitHub Actions for 90 days. The raw and filtered datasets are not committed as large binaries to Git.

## Interpretation limits

- The market-favourite report is a descriptive closing-market benchmark, not an independent model backtest.
- Bookmaker rows for the same event are correlated; row counts are not independent match counts.
- ROI uses one flat unit per bookmaker-market row and includes pushes in total stake; decisive hit rate excludes pushes.
- This source contains no CBA data. No CBA odds are inferred or substituted.
- Do not claim model edge, ATS/OU accuracy, CLV or profit from this sample until independent pregame predictions are joined by event and settled using the exact market line.

