# Football V9 data layer

Football is an independent domain. It must not share NBA/CBA training samples, counters, model weights, calibration, or settlement logic.

## Components
- schema/match_record.schema.json: canonical pre-match snapshot schema.
- mapping/titan007-field-mapping.md: source-to-canonical mapping and direction rules.
- converter/football_normalizer.py: deterministic conversion helpers for extracted Titan007 values.
- sequence.json: football-only archive counter.
- records/: immutable pre-match snapshots.

## Capture lifecycle
Read the selected page; verify match ID, competition, kickoff and home/away identities; preserve raw fields; convert each market; validate; check duplicates; allocate a football-only sequence; write and read back. Only then report saved. Extraction tests do not receive IDs or enter the archive. Settlement and review are separate append-only records.

## Direction rules
1X2 order is home/draw/away. Asian handicap is stored from the home-team perspective: negative means home gives; positive means home receives; zero means level. The source line, quoted side and direction verification must be retained. If the source orientation is uncertain or contradictory, block prediction and archive rather than guessing. Totals preserve line plus over/under prices. Half-time, corners and cards remain separate market families.

This establishes the dictionary, conversion contract and archive structure. It is not a continuously running browser scraper, production database connection, or trained model. Browser extraction, validation, GitHub persistence and model execution remain separately verifiable steps.
