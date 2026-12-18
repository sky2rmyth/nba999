# GitHub-only three-sport archive

This repository can store the historical archive without Supabase or another database service.

## Independent datasets

- `data/archive/nba/`
- `data/archive/cba/`
- `data/archive/football/`

Each sport stores append-only JSON Lines streams:

- `matches.jsonl`: match identity, teams, competition, kickoff, source and captured page data.
- `odds_snapshots.jsonl`: immutable opening/current odds and line snapshots.
- `predictions.jsonl`: model version, probabilities, picks and recommendation.
- `simulations.jsonl`: simulation count, parameters and distributions.
- `results.jsonl`: final scores and settlement.
- `training.jsonl`: training run metadata and metrics.

The independent counters in `counters.json` allocate NBA-00000001, CBA-00000001 and FB-00000001.

## Write a record

Open **Actions → GitHub Archive Writer → Run workflow**.

Choose the sport and record type, then paste a JSON object into Payload. For a new match, choose kind `match` and include `home_team` and `away_team`; the workflow allocates the next code. For odds, prediction, simulation, result or training records, supply the existing match code in the Match Code field.

The workflow serializes writes, appends a JSONL record and commits it to GitHub. The workflow requires repository Actions write permission and the default token's Contents: write permission.

## Important limitations

- GitHub is being used as a versioned file archive, not a relational database. Querying and aggregations require Python scripts or GitHub Actions.
- Do not store secrets, API keys, private user data or credentials in archive records.
- Large volumes of odds ticks and simulations can grow repository history; periodically export/compress old records if the archive becomes large.
- A commit to this repository is the persistence confirmation. A chat analysis that has not triggered a successful archive workflow is not yet stored.
- This archive writer is an initial storage layer. Existing NBA/CBA/football prediction pipelines must be connected to it before every analysis is automatically archived.
