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
