# CBA V11 historical calibration status — blocked by sample coverage

Date: 2026-12-19  
Branch: `v11/cba-experiments`  
Model: `CBA-V11-RIDGE-ELO-EXPERIMENTAL`

## Repository data audit

Current CBA market-history files contain:
- 44 market observations in `data/market-history/observations.jsonl`.
- All 44 observations belong to a single upcoming fixture (event ID `743765`), across opening/live snapshots and spread/total markets.
- 10 historical result rows in `data/market-history/historical-results.jsonl`; all are head-to-head results for the same two teams, spanning multiple seasons. These are not 10 independent league fixtures and are not a valid calibration sample.
- No sufficiently broad event-level historical odds + final-score dataset is present.

## Calibration decision

**NOT CALIBRATED — INSUFFICIENT EVENT COVERAGE.** The new Platt audit correctly refuses promotion when a market has fewer than 100 chronological training events and 50 untouched test events. Repeated bookmaker rows, opening/live snapshots, or repeated head-to-head meetings must not be counted as independent event samples.

No CBA calibrated probability, market edge, hit rate, or ROI is reported from these files. Doing so would create false precision.

## Free-data source leads (not yet ingested)

- The CBA league data server exposes finished-game player box-score records through its `player-match-datas/data-count` endpoint. The public hoopR documentation describes the endpoint and returned player/team rows. This establishes technical access, not a confirmed ML/commercial reuse licence or stable service guarantee.
- BALLDONTLIE publishes a CBA API with player season averages and game data, but its current published paid tiers begin at USD 9.99/month; it is not treated as a free production source.
- Until source terms, rate limits, historical depth, and stable event IDs are verified, these feeds remain research leads and are not written into the production training store.

## Required next data gate

1. Accumulate at least 150 unique completed CBA fixtures with verified pre-match prices for each market, preferably multiple seasons.
2. Keep one canonical event-market row per fixture and bookmaker benchmark; opening and closing quotes must be separately timestamped.
3. Match team/player identifiers and final scores to the same fixture.
4. Build chronological rolling-origin folds; keep all bookmakers for one event inside the same fold.
5. Only then fit Platt/temperature calibration and compare Brier, Log Loss, ECE and event-cluster bootstrap ROI against the no-vig market.

CBA remains independent from NBA and football. No cross-sport data or calibrator is reused.
