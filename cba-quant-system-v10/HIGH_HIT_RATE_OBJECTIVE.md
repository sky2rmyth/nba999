# High-hit-rate prediction objective — V10

## Product objective
This is an analysis and prediction system, not a score-only regression demo. Every fixture must emit a directional forecast for every requested market:
- Basketball (NBA/CBA): winner, home handicap side (home gives/takes points), and over/under at the frozen total.
- Football: 1X2, Asian handicap side, and over/under at the frozen total.

The system must not systematically favor home/away, favorite/underdog, over/under, or spread/underdog. Side selection is based on estimated probabilities and independently checked line orientation.

## High-hit-rate design
1. Predict full outcome distributions, not only a single expected score.
2. Use sport-specific features and models; no cross-sport training or shared fitted weights.
3. Blend a score-distribution model with a de-vigged market prior only when the exact line and both sides' prices are available.
4. Calibrate probabilities using chronological out-of-sample predictions only (isotonic or Platt/beta calibration selected by walk-forward log loss/Brier, never in-sample fit).
5. For each market and direction, report probability, line, odds, implied probability, edge, EV, calibration sample size, Wilson 95% lower bound, and settlement status.
6. Always output the most likely direction as a diagnostic forecast. Promote to a formal high-confidence recommendation only if all release gates pass: calibrated probabilities, >=50 comparable out-of-sample observations, probability >=65%, Wilson lower bound >=60%, edge >=4 percentage points, and EV >=2%. These are conservative initial gates and must be tuned only on validation data, then frozen before holdout evaluation.
7. Keep PASS as a stake/recommendation status, never as a substitute for a directional forecast.

## Evaluation and anti-overfit rules
- Chronological expanding-window/walk-forward splits; final untouched holdout.
- Report per market, league, line bucket, odds bucket, favorite/underdog, home/away, and season.
- Track hit rate with sample size and Wilson interval, Brier, log loss, calibration curve, ROI at recorded odds, push/half-win/half-loss settlement, and CLV only when comparable closing lines exist.
- Compare against no-vig market baseline and simple sport-specific baseline on the exact same fixtures.
- No leakage from final scores, closing data unavailable at prediction timestamp, or postgame injury/news.
- Do not claim a high hit rate from tiny samples, diagnostic-only manual probabilities, or data without recorded odds.

## Data-source and licensing policy
Only ingest public datasets whose license/terms permit the intended automated model-training use. Preserve source URL, license, retrieval timestamp, file hash, schema, event key, bookmaker, market, line, odds, and time-to-kickoff. Free-to-view is not automatically permission for automated AI/model training. If rights are unclear or the source explicitly excludes automated training, do not ingest it.

## Current verified limitation
The existing NBA/CBA historical score sets contain completed results and pregame form features but do not contain historical bookmaker handicap/total labels. They can train score distributions, not validate ATS/total hit rates or ROI. The new recommendation gate enforces that distinction. Football score-derived 1X2/total backtests exist, but Asian handicap and odds/ROI remain unvalidated in the current CC0 results set.
