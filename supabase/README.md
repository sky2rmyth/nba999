# V9 Three-Sport Archive

## Deploy the initial database

1. Open the Supabase project used by the NBA V9 pipeline.
2. Open **SQL Editor** and create a new query.
3. Copy the complete contents of `migrations/20261218_init_three_sport_archive.sql` from this repository.
4. Run it once. The migration is idempotent for the schema objects and can safely be re-run.
5. In GitHub Actions secrets, confirm `SUPABASE_URL` and `SUPABASE_KEY` are configured for the same project. Use the service-role key only in server-side GitHub Actions secrets; never commit it.
6. Verify that the tables listed below exist in Supabase Table Editor.

## Tables

- `matches`: master match records and generated IDs (NBA-00000001, CBA-00000001, FB-00000001).
- `odds_snapshots`: immutable odds and line snapshots.
- `predictions`: model predictions and recommendations.
- `simulation_logs`: simulation parameters and outputs.
- `match_results`: final scores and settlement state.
- `model_versions`: per-sport model version registry.
- `training_logs`: per-sport training runs and metrics.
- `sport_counters`: independent ID counters for NBA, CBA and football.

All sport-specific tables carry a `sport` discriminator. Keep model artifacts, feature pipelines, training datasets and evaluation strictly separated by sport.

## Important

Committing a migration to GitHub does **not** execute it in Supabase. The SQL must be run in the target Supabase project (or deployed with the Supabase CLI after linking the project). Do not claim that the live database is ready until the migration has been applied and verified.
