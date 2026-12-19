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

## Live acquisition result and fallback status (2026-12-19)
- The optional GitHub Actions sample tried `LeagueGameFinder` for 2025-26 but `stats.nba.com` timed out after the configured retries. No NBA player/rotation files were produced by that run. The fetcher remains available for a machine/network that can reach the official endpoint; do not treat the failed run as acquired data.
- A separate public GitHub data project advertises 30 seasons of play-by-play, possessions and lineup stints in Parquet with no API key. Its companion R package is MIT-licensed, but the dataset repository itself does not show an explicit data license. The package's MIT code license does not automatically license the underlying data, so the project is a research lead only until dataset rights are clarified.
- The NBA V11 pipeline therefore still does not consume player availability, four-factor or RAPM features. Existing 20-feature Ridge+Elo remains the experimental score model; the new helpers and fetcher are not yet evidence of a trained player-impact model.
