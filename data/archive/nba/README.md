# NBA archive

Independent NBA history stream. NBA records use their own ID counter, data folder, model versions, calibration and training history; never mix with CBA or football.

Streams:
- matches.jsonl — match identity and page snapshot
- odds_snapshots.jsonl — opening/current spread and totals; preserve raw Titan007 values and normalized home handicap separately
- analyses.jsonl — full pregame evidence, direction checks, reasoning, model status and uncertainty
- simulations.jsonl — only simulations actually executed, with runs/seed/parameters/distributions
- recommendations.jsonl — spread, total and optional moneyline decision, exact line/odds, confidence, probabilities when genuinely produced, rationale or PASS
- predictions.jsonl — structured model outputs retained for pipeline compatibility
- results.jsonl — final scores, settlements and review
- training.jsonl — dataset/version/metrics

NBA/Titan007 handicap sign convention: normalize raw handicap using home_handicap = -raw_handicap; positive means home receives points, negative means home gives points. Preserve the original raw line alongside the normalized value.

All records after match creation must link to the same NBA match_code. Do not write fabricated probabilities or unexecuted simulations.
