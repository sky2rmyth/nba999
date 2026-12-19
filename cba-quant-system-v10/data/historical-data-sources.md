# CBA V10 — free historical market data sources

Last checked: 2026-12-19 (UTC).

## HoopsAPI free tier (market data)

- Free plan: 10 API requests per day; no card required.
- GET /v1/games?competition=CBA lists upcoming CBA games with odds.
- GET /v1/games/{game_id} continues to serve an archived game and its last pre-tip closing main lines after tip-off.
- The free collector reserves one request for the schedule and uses at most nine requests for archived games already discovered from the schedule.
- GET /v1/games/{game_id}/history and season bulk downloads are Data-plan features, not free-tier entitlements.
- HoopsAPI's historical-data page offers a signup-gated sample of the first 20% of the current CBA season. This is a bounded sample, not an unrestricted free historical archive.
- Terms prohibit resale, redistribution or sublicensing of raw odds. Use the collector only for the account owner's private model research. Raw payloads are stored in private Supabase tables and must not be committed to this public repository or uploaded as public GitHub artifacts.

Official references:
- https://hoopsapi.com/pricing
- https://hoopsapi.com/docs
- https://hoopsapi.com/features/historical-odds-api
- https://hoopsapi.com/historical-data
- https://hoopsapi.com/legal/terms

## Required one-time setup

1. Create a free HoopsAPI account and obtain an API key.
2. In the owner's Supabase SQL Editor, run data/supabase/cba-hoopsapi-private-schema.sql.
3. Add these repository Actions secrets:
   - HOOPSAPI_KEY
   - SUPABASE_URL
   - SUPABASE_KEY (service-role key; keep private)
4. Run .github/workflows/cba-hoopsapi-private-collector.yml manually once. The workflow is scheduled daily after setup.

## Data limitations and safeguards

- The free tier does not grant bulk historical downloads for past CBA seasons.
- The API collector can only archive game IDs that were observed while upcoming and then fetched after the game moved to archived status. It cannot backfill unknown historical game IDs.
- The current-season 20% sample requires account signup and must be imported separately if the provider supplies the file.
- API responses are treated as private raw data. Do not copy them into this public Git repository.
- Do not train on existing local CBA results-only cache until its original source, licence and data scope are documented. Results-only rows cannot validate spread or totals hit rate without contemporaneous market lines.
- Keep CBA records isolated from NBA and football.

## Execution

The private collector writes only to:
- public.cba_hoopsapi_game_ids
- public.cba_hoopsapi_archived_games

Both tables have RLS enabled and revoke anon and authenticated access. The service-role secret is required by GitHub Actions.
