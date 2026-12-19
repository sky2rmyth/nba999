# CBA free-data acquisition status

Updated: 2026-12-19

## Decision: a free route exists, but it is not bulk-download

A compliant-looking free collection route has now been identified through HoopsAPI:

- The Free plan includes 10 requests per day across competitions/providers.
- The API's finished-game endpoint `GET /v1/games/{game_id}` serves archived games with closing odds on every plan.
- The API covers Chinese CBA, and the 2026-27 season is listed with 180 games as of 17 December 2026.
- Full past-season bulk downloads (including 2025-26 and earlier CBA seasons since 2021-22) require the paid Data plan. A free sample covering the first 20% of a season is offered after signup.
- Terms permit use of the API for the user's own purposes but prohibit resale, redistribution or sublicensing of raw odds data. The terms do not expressly name model training, so large-scale retention/training should be confirmed with the provider first.

References:
- API documentation: https://hoopsapi.com/docs
- Historical CBA season and sample policy: https://hoopsapi.com/historical-data
- Pricing: https://hoopsapi.com/pricing
- Terms: https://hoopsapi.com/legal/terms

## Sources excluded

- **Bet-Done China CBA database:** its Terms of Use state that knowledge-base files are for personal, non-commercial use and prohibit reselling and bulk automated downloading. Do not ingest into this automated pipeline without written permission.
  - Database: https://bet-done.com/en/knowledge/databases/basketball/china-china-cba
  - Terms: https://bet-done.com/en/about/terms

## Next implementation step

1. Create a free HoopsAPI account and API key.
2. Add the key as a GitHub Actions secret named `HOOPSAPI_KEY` (never commit the key to the repository).
3. Use the free request quota to collect CBA closing odds for games whose IDs have been captured from the upcoming-game feed. Keep raw odds private and do not upload them to this public repository or public artifacts.
4. Request the free first-20% historical CBA sample if the provider makes it available to the account; ingest only after confirming the sample terms allow internal model training.

Until the API key is configured, no HoopsAPI CBA odds have been downloaded. Do not claim CBA historical odds have been acquired.

Keep CBA independent from NBA and football. Do not fabricate CBA market lines or transfer other leagues' odds into this model.
