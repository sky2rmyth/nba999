# GitHub-only three-sport archive

The repository is the durable append-only archive. NBA, CBA and football have independent folders, counters, model versions and training histories.

## Per-match record streams

- `matches.jsonl`: match identity, teams, competition, kickoff, source and page snapshot.
- `odds_snapshots.jsonl`: immutable opening/current odds, raw lines and normalized handicap values.
- `analyses.jsonl`: complete pregame reasoning, source facts, team-form assessment, market interpretation, uncertainty, model version and calibration status.
- `simulations.jsonl`: actual simulation count, seed, parameters, score/line distributions and run status. Never claim a simulation that was not executed.
- `recommendations.jsonl`: final market-by-market decision, side, line, odds, probability only when genuinely produced, confidence, stake tier if used, rationale, invalidation conditions and PASS reasons.
- `predictions.jsonl`: structured model output and final pick snapshot (kept for compatibility with existing pipelines).
- `results.jsonl`: final scores, market settlements and recommendation outcomes.
- `training.jsonl`: training run metadata, dataset boundaries, model version and evaluation metrics.

Every non-match record must carry the existing sport-specific `match_code`. NBA, CBA and football identifiers are never shared.

## Recommended write order for every pregame analysis

1. Write the match and source-page snapshot.
2. Write the opening/current odds snapshot, preserving raw Titan007 handicap text and the normalized home handicap separately.
3. Write one analysis record containing the actual evidence reviewed, reasoning, model/version and calibration status.
4. Write simulation records only for simulations actually run.
5. Write a recommendation record for every market considered, including PASS decisions and reasons.
6. After the event, append the result and settle each recorded recommendation against the exact archived line.

Analysis and recommendation records are separate from raw match data and are linked by the same match code. A recommendation must preserve the exact line and odds available at decision time; do not overwrite it when the market moves.

## Write a record

Open **Actions → GitHub Archive Writer → Run workflow**. Choose sport and kind, supply the existing match code for all non-match records, and paste a JSON object into Payload. For a new match, choose kind `match` and include `home_team` and `away_team`; the writer allocates the next code.

The workflow serializes writes and commits JSONL records. A successful Git commit and readback are the persistence confirmation; a chat response alone is not proof of storage.

## Quality rules

- Store the model's actual analysis and recommendation, not just source-page data.
- Record probabilities only when calculated by a real model or simulation; label exploratory estimates as uncalibrated.
- Store PASS as a valid decision, with the reason and markets considered.
- Keep original source values, normalized values, units and timestamps.
- Never store secrets, API keys, credentials or private user data.
- This GitHub archive is versioned file storage, not a relational database. Existing analysis pipelines still need explicit integration with this writer to guarantee fully automatic archival.
