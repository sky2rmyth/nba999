# CBA V10 — historical data source policy

Last checked: 2026-12-19 (UTC).

## Current approved data

- Completed-game score history: the existing BALLDONTLIE completed-game dataset already archived in this branch. It supports score-model training and score-based diagnostics only.
- Match-page snapshots: user-provided pregame pages are archived with the exact market line, odds, timing and direction audit when available.
- Daily prediction and settlement records: append-only project ledger, used for postgame evaluation and future calibration once enough verified probability observations exist.

## Explicit exclusions

- HoopsAPI is not used by this project. No API key, paid plan, private Supabase table, or provider-specific collector is required.
- Do not use any paid data source, bypass a paywall, or infer missing historical odds from final scores.
- Do not claim spread/total historical calibration or ROI from score-only data.

## Known data gap

At present there is no verified, licensed, free, sufficiently complete CBA historical odds dataset in this repository. The existing free score history cannot be treated as a historical spread/total label set. Until a suitable source is independently verified, CBA will issue a directional forecast for every captured market, clearly mark it as uncalibrated, and keep formal betting eligibility disabled.

## Data requirements for future additions

Any new free dataset must document source, licence/terms, retrieval date, event identifiers, timezone, market/line convention, bookmaker, odds timestamp, closing/opening status, settlement rules and checksum. Keep CBA isolated from NBA and football. Deduplicate by event + market + bookmaker + line + timestamp; never treat multiple bookmakers on the same match as independent match samples.
