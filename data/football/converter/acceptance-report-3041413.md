# Football V9.1 Titan007 conversion acceptance

Date: 2026-12-18
Source page: https://zq.titan007.com/analysis/3041413sb.htm
Source match ID: 3041413
Purpose: extraction/conversion acceptance test only; NOT a production match archive.

## Identity cross-check
- Competition: 澳超, 2026-2027 season, 第9轮.
- Home: 悉尼FC, team ID 2909.
- Away: 珀斯光荣, team ID 2913.
- Kickoff source text: 2026-12-18 16:40 星期五.
- Venue: 安联体育场; weather: 多云, 20–21°C.
- Home/away identity was checked against the page header and the linked team IDs.

## Conversion result
The page's multi-bookmaker table exposed 15 bookmaker rows. The test conversion normalized:
- 30 European 1X2 rows (15 opening + 15 current), ordered home/draw/away.
- 30 Asian handicap rows (15 opening + 15 current), retaining the source Chinese line, bookmaker, water prices, period and phase.
- 30 goals-total rows (15 opening + 15 current), retaining the source line and over/under prices.

Asian handicap conversion uses the page's explicit home-team / handicap / away-team columns. All captured Asian handicap rows are home-favourite lines. Opening normalized home lines observed: -0.50, -0.75 and -1.50. Current normalized home lines observed: -1.00 and -1.25. The -1.50/-1.25 values are retained as displayed for bookmaker 1x* and are not silently averaged away.

Goals-total opening lines observed: 2.50, 2.75 and 3.00. Current lines observed: 2.50 and 2.75. Split line 2.5/3 is represented as 2.75 while the original source string is preserved.

## Team/context fields confirmed
The page provides overall and same-venue scoring splits, recent six-match handicap/total outcomes, and player-level absence rows. The extraction test confirmed:
- Home overall row: 15 GF, 10 GA, +5 GD; same-venue: 9 GF, 6 GA, +3 GD.
- Away overall row: 11 GF, 10 GA, +1 GD; same-venue: 2 GF, 5 GA, -3 GD.
- Injury/absence entries are available as player, position and reason rows; they are retained as source facts, not converted from narrative guesses.

## Functional checks
- Chinese handicap labels parsed: 平/半, 半球, 半/一, 一球, 一/球半, 球半.
- Home perspective sign checked: home giving -0.75 / -1.00; away-quoted side is inverted only when explicitly identified.
- Unverified handicap direction raises an error and blocks conversion.
- Split total 2.5/3 normalizes to 2.75 and preserves its source label.
- The committed converter was exercised against all 15 extracted bookmaker rows; it generated 30 rows each for 1X2, Asian handicap and goals totals. All rows passed line/sign/value assertions.
- The committed unit-test suite passed 8/8 tests (including Chinese handicap parsing and away-perspective inversion).
- Full automated JSON Schema validation and a CI workflow run remain pending.

## Known gaps before production capture
- Kickoff UTC remains null until the page timezone is explicitly established; original local display text is retained.
- A raw HTML snapshot was not supplied by the browser read, so raw_snapshot_available remains false.
- Betfair exchange matched-volume fields are blank/zero on this page and must remain null/zero as sourced, not inferred.
- Detailed head-to-head list, all half-time bookmaker rows, and full corner/card time-series still need dedicated parser coverage.
- This test did not run a football prediction model or a production database write.

## Archive guard
This page remains a test fixture only. No Football record ID was allocated, `data/football/sequence.json` remains at `next_id: 1`, and no file was written under `data/football/records/`.
