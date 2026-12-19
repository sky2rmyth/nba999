# CBA V10.1 pipeline contract

## Flow
1. Validate a CBA-only page snapshot.
2. Require explicit CBA team profiles and league baselines; never infer missing statistics.
3. Estimate score distributions with the transparent CBA baseline.
4. Run one reproducible Monte Carlo sample set per event/model version and evaluate spread and total from the same draws.
5. Evaluate both sides after removing vig; require both conditional edge and unconditional EV thresholds. Otherwise persist NO_BET.
6. Append the original snapshot and each market evaluation to the CBA-only SQLite archive.

## Handicap direction gate
For spread markets, `line` is normalized as `home_spread`: negative means the home team gives points; positive means the away team gives points. A source extractor must set `direction_verified=true` only after cross-checking the home/away labels, favorite team identity, market heading and corroborating book/page data. A false or missing flag is never silently interpreted as a direction.

## Supported markets
- Spread: both home and away sides.
- Total: both over and under sides.
- Moneyline: retained in the page snapshot but skipped by this version; no fabricated probability.

## Required inputs and limitations
TeamProfile values (pace, offensive rating, defensive rating and sample counts), league pace, league offensive rating and home-court points must come from a separately validated CBA data source. This pipeline is executable plumbing around a transparent baseline; it is not a trained or backtested production model. Historical fitting, walk-forward validation, calibration and ROI gates remain prerequisites for live recommendations.
