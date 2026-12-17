# V9 Three-Engine Rollout

Status: initial isolated simulation cores committed on branch `v9-three-engine-rollout`.
This is a code scaffold, not a production-ready/deployed prediction service.

## Isolation
- NBA: `nba-quant-system/app/v9_engine.py` (NBA data, model artifacts, history and config remain under NBA namespace).
- CBA: `cba-v9/` (separate engine, seed, calibration slots, data namespace).
- Football: `football-v9/` (separate Poisson score model, data namespace and parameters).
- No shared fitted weights, team ratings, databases or prediction history.

## Market conventions
Basketball spread input is the signed handicap attached to the HOME team. Example: home -5.5 is passed as `home_spread=-5.5`. The parser must normalize the source page to this convention before inference. Football markets are independent 1X2, totals and BTTS.

## Hard gates before a real recommendation
1. Verify source event identity, home/away identity, market orientation, line, odds, timestamp and bookmaker.
2. Missing, stale or conflicting odds => PASS.
3. Never substitute a missing injury/lineup feed with a neutral assumption without flagging it.
4. Use time-split walk-forward validation; no random train/test leakage.
5. Calibrate probabilities by league and market; report Brier, log loss, ECE, CLV and ROI with sample size.
6. No recommendation until calibrated validation passes pre-registered thresholds.
7. Persist raw source snapshots and immutable prediction snapshots for backtesting.

## Data integration blockers
- NBA: existing `nba999` code currently has a formula probability shortcut and a simulation log reporting zero runs in the inspected prediction engine. Replace those paths only after the complete data/odds parser and tests are audited.
- CBA: official CBA schedule/statistics source is discoverable, but odds history, lineup/injury coverage and data rights/availability must be verified. Official CBA API details: https://cbaleague.com/ and https://py.sportsdataverse.org/docs/cba/reference/cba/
- Football: fixture/results sources are available; xG, lineup and pre-match odds history need a verified provider and credentials. API-Football documents pre-match odds with limited historical retention: https://www.api-football.com/documentation-v3

## Run locally
NBA: `python -m pytest` from `nba-quant-system` after installing its requirements.
CBA: `python cba-v9/engine.py` is a library module; import `simulate`.
Football: `python football-v9/engine.py` is a library module; import `simulate`.

The normal-distribution NBA/CBA score residuals are provisional placeholders. The Poisson football engine is a baseline. None of these probabilities should be treated as calibrated betting probabilities until historical fitting and out-of-sample evaluation are complete.
