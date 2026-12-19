# CBA V11 data-source and ingestion policy

## Approved now
- Existing completed-game score cache: usable for team score-form/Elo experiments.
- Manually exported official CBA team/player box-score CSVs: accepted by `app/import_cba_boxscores.py` only when event ID, event time, team/opponent identity and required box-score counts are present. The importer derives four factors from actual counts and the opponent's defensive rebounds. It never infers box-score counts from final scores.

## Investigated, not enabled
- The CBA public data site is documented by SportsDataverse as an unofficial wrapper around the routes used by cbaleague.com's Vue application. Responses are encrypted; the documentation says the site terms have not been ruled on and payloads are not redistributed. This project therefore does not automate requests, decrypt responses, use residential proxies, or redistribute payloads until terms and permitted access are confirmed.
- The public endpoint documentation lists player box, advanced player box, team four-factor, schedule and play-by-play routes, but it also warns about duplicated player rows, uneven historical coverage, missing shot coordinates and text-only play-by-play.

## Required CSV columns
`game_id,event_time,team,opponent,fgm,fg3m,fga,fta,tov,orb,drb`.
Optional provenance columns: `source,source_url,source_license`.
Each finished game must have exactly two team rows.

## No false completeness
The importer marks unknown source licensing as `not_verified`. Do not use such data in redistributed datasets or claim the source is open-licensed. Keep raw exports local unless redistribution rights are established.

## Historical CBA odds status and import contract
- A public basketball-data index claims to list CBA and international league odds, but its repository page does not expose an explicit data license or sufficiently auditable source provenance. It is **not approved for ingestion or redistribution** yet.
- The CC BY 4.0 Odds-API.io sample contains NBA and Premier League rows but explicitly contains no CBA rows.
- CBA historical odds therefore remain a data gap. The new `app/import_cba_market_history.py` accepts independently licensed/exported records only when every row includes source URL, source license, event time, bookmaker, market, period, timing, actual published line and decimal prices. Spread sign must be explicitly declared as `home_handicap`. Records without verified rights or settled scores remain archived but are not training-eligible.
- Daily user-supplied page snapshots continue to accumulate prospective CBA market observations; do not reconstruct old lines from final scores or current odds.

## Current repository CBA market sample audit (2026-12-19)
- `snapshots.jsonl`: 1 captured CBA event.
- `observations.jsonl`: 44 market observations for that same event: 22 spreads and 22 totals, from 11 bookmaker labels, with opening/live timing.
- `historical-results.jsonl`: 10 historical matchup rows for the same two teams. These contain historical spread/total lines and final scores, but do not contain historical bookmaker prices or a broad league sample.
- This is a useful first real sample, but it is **not enough** to calibrate CBA spread/total probabilities, compare bookmakers or claim ROI. The ten historical games are highly correlated by team pair and span different dates/seasons.
- Keep the 44 opening/live observations as prospective snapshots. Do not relabel live as closing. The ten historical lines may be used for settlement/line-direction QA, but not price-based ROI or a league-wide calibration set.
- Current CBA completed-game cache is score-oriented; verified player-level box scores and possessions have not yet been imported. The new CSV importer is ready, but the repository does not yet contain a broad, licensed CBA box-score dataset.

## Additional free-source checks
- BALLDONTLIE's CBA API offers some free-account access, but its published docs place per-game player box scores at the GOAT tier. That paid player-stat endpoint is excluded from this free-only build. Do not treat the free account as free player-box access.
- CBA's official 2022-23 domestic-player whitepaper is a public reference for registered-player profiles and selected testing/career information, but it is not a historical per-game box-score feed and cannot produce RAPM or game-level Four Factors.
- Current decision: use official game-page exports when available and preserve the source URL/license metadata; no paid API and no encrypted-endpoint automation.

### Player-level CBA box-score import
`app/import_cba_player_boxscores.py` accepts manually exported per-player game rows (player ID, minutes in seconds, points, shooting attempts/makes, rebounds, turnovers and optional plus-minus). It preserves null optional stats, calculates eFG% and TS% only when denominators exist, and requires source URL/license metadata. It does not infer lineup stints from player box scores; RAPM requires actual on-court lineup stints and possession-level point segments.
