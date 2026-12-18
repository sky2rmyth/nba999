# Titan007 → Football V9 mapping

## Identity
- Page match ID and URL → source.match_id / source.url; never use team names as unique identity.
- Competition, season, round → match.competition / season / round.
- Header home/away names and linked team IDs → match.home_team / away_team. Header order is authoritative and must be cross-checked against team links.
- Kickoff text is retained verbatim; UTC conversion requires a known source timezone.
- Page update time and extraction time are separate fields.

## Odds
- European odds: one row per bookmaker, ordered home/draw/away.
- Asian handicap: opening/current rows remain separate. Preserve raw source line and raw row.
- Canonical home_line: negative = home gives handicap; positive = home receives; zero = level. If source is quoted from away perspective, invert only after verifying that perspective. Preserve source_favorite_side and direction_verified.
- If direction is ambiguous or contradictory, block prediction and do not archive. Never infer from team names, page layout assumptions, or prior sports.
- Goals totals: store line, over price and under price independently. Preserve source notation (e.g. 2.5/3) and normalize split lines to midpoint only with explicit source evidence.
- Half-time uses first_half; full-time uses full_time.
- Corner totals and card totals have their own arrays, not goals_total.

## Team and match features
Standings include rank, played, W/D/L, points, GF/GA/GD and overall/home/away splits.
Recent form and head-to-head retain date, opponent, home/away, HT/FT score, result, Asian handicap settlement and total settlement.
Scoring patterns include 0/1/2/3/4+ goals, first-goal timing, 10-minute bands, half splits and HT/FT matrix.
Schedule/rest includes previous/next fixtures and rest days. Injury/lineup rows require player identity, team, status, source and update time; unnamed narrative summaries remain raw text.
Editorial tips are excluded from model features and ground-truth labels.

## Settlement
After the match, use verified final score and the exact archived line/price snapshot. Distinguish win, loss, push, half-win, half-loss and void. Never use editorial tips as labels.
