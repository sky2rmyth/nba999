# FOOTBALL archive

Independent football history stream. Football records use their own FB identifier counter, model versions, calibration and training history; never mix with NBA or CBA.

Streams:
- matches.jsonl — match identity, competition, kickoff, source page and extracted team data
- odds_snapshots.jsonl — 1X2, Asian handicap, totals and source timestamps
- analyses.jsonl — full pregame evidence, home/away orientation, team form, injuries, market movement, reasoning and limitations
- simulations.jsonl — only actual simulation runs, including method, run count, seed, parameters and scoreline distributions
- recommendations.jsonl — 1X2, Asian handicap and totals decisions, exact line/odds, probability when genuinely produced, rationale and PASS decisions
- predictions.jsonl — structured model outputs retained for pipeline compatibility
- results.jsonl — final score, market settlement and review
- training.jsonl — dataset/version/metrics

Every record after match creation must link to the same FB match_code. Preserve home/away orientation and source raw lines. Distinguish uncalibrated baseline estimates from validated probabilities; never claim simulations that were not actually run.
