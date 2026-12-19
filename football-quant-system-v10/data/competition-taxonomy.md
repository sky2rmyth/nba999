# Football V10 competition taxonomy and routing

## Classification hierarchy
1. **Domestic leagues**: each competition/season has its own parameter scope (e.g. Premier League, La Liga, Bundesliga, Serie A, Ligue 1, Championship).
2. **Domestic cups**: independent cup model scopes; include round, single/two-leg tie, replay rules if applicable, extra-time/penalty settlement and rotation context.
3. **Continental club competitions**: separate UEFA Champions League, Europa League, Conference League; separate AFC Champions League Elite and AFC Champions League Two. Add stage, league-phase/knockout, leg, aggregate score and qualification incentives.
4. **National-team major tournaments**: separate World Cup, European Championship, Asian Cup, Copa América, AFCON. Include tournament edition, host, neutral/home venue, group/knockout stage and extra-time settlement rules.
5. **National-team qualifiers**: separate by competition and confederation/qualification round; account for two-leg aggregates where relevant.
6. **International friendlies**: isolated model; lower lineup certainty, unusual substitutions and motivation context.

## Page extraction fields
- raw competition label and optional official competition code
- canonical competition_id, tier1, tier2, sport_scope, region, format
- season/edition, stage/round, group, leg, first/second leg, aggregate score
- venue, neutral_venue, host nation, kickoff, home/away team type (club or national team)
- match status and settlement market scope (90-minute, extra time included, qualification)

## Routing rules
- Use exact curated aliases or trusted competition code; no fuzzy guessing from team names.
- Unknown/ambiguous competition => UNKNOWN / HOLD / NO_MODEL.
- A competition-season is the base training cohort. Cup and national-team data never enter domestic-league model training.
- Continental club models use their own match cohort and an explicit cross-league team-strength layer; do not naïvely pool domestic league goals across countries.
- National-team tournaments use national-team-only data; qualifiers and friendlies remain separate.
- Shared score-distribution code is allowed, but fitted parameters, calibration, decision thresholds and backtest ledgers remain scoped to the competition/model key.
- Always model match format, venue neutrality, stage, aggregate score, rest/travel and lineup uncertainty when observed. Missing fields remain missing; no fabricated values.
- Store raw source labels and classification decision for audit. Reclassification creates a new versioned record, never overwrites old snapshots.

## Example classifications
- English Premier League => LEAGUE / DOMESTIC_LEAGUE / league:ENG_PL
- FA Cup => DOMESTIC_CUP / cup:ENG_FA_CUP
- UEFA Europa League => CONTINENTAL_CLUB / EUROPE_CLUB / continental:UEFA_UEL
- FIFA World Cup => NATIONAL_TEAM_MAJOR / WORLD_CUP / national:FIFA_WORLD_CUP
- UEFA European Championship => NATIONAL_TEAM_MAJOR / CONTINENTAL_NATIONAL / national:UEFA_EURO
- AFC Asian Cup => NATIONAL_TEAM_MAJOR / CONTINENTAL_NATIONAL / national:AFC_ASIAN_CUP
- Unmapped label => UNKNOWN / HOLD; never silently assign a generic league model.
