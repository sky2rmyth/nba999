# NBA V11 player, lineup and RAPM data

## Free source paths
1. `nba_api` (MIT-licensed client) wraps NBA.com stats endpoints without an API key. The retrieved data itself remains subject to NBA.com Terms of Use. Use low request rates, local caching and no redistribution by default.
2. Per-game endpoints: BoxScoreTraditionalV3, BoxScoreAdvancedV3, BoxScoreFourFactorsV3, BoxScoreSummaryV3 and GameRotation. These provide player/team box scores, advanced metrics, four factors, inactive-player data and player stints/rotations where available.
3. `nbadatar` publishes Parquet play-by-play, possessions and lineup data for 1996-97 through 2025-26; its package is MIT licensed. Its upstream NBA feed provenance and field availability still need to be recorded per season before use.
4. SCORE Sports Data Repository publishes an example 2022-23 NBA stint/RAPM design matrix with player IDs, possessions and points. Use as a reproducibility fixture, not as a substitute for a rolling current-season feed.

## Acquisition
Install optional dependencies with `pip install -r requirements-player-data.txt`. Fetch explicit game IDs:
`python app/acquire_nba_player_data.py --game-id 0022500001`.
The fetcher writes raw JSON to local `data/player_data/nba/`, throttles requests and records endpoint errors. It does not commit raw NBA data to Git. You can supply individual game IDs or let `LeagueGameFinder` discover a season's game IDs, for example:
`python app/acquire_nba_player_data.py --season 2025-26 --season-type "Regular Season"`.
For a first pass, use a single season and allow the job to cache the per-game endpoints locally.

## RAPM
`app/player_data.py` builds signed lineup stints (+1 for home players, -1 for away players), scales outcomes to points per 100 possessions and fits possession-weighted Ridge RAPM. A valid stint must contain ten distinct player IDs and a positive possession count. RAPM is research-only until the complete season feed is validated and evaluated out of time.
