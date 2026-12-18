# Chat-triggered Titan007 page capture

## Operator workflow
1. The user opens the target Titan007 pre-game analysis page in the connected browser.
2. The user sends the exact request: `提取页面并分析` (or explicitly asks for extraction only).
3. ChatGPT reads the currently selected/open tab using the connected browser context. A page URL alone does not prove the page contents were read.
4. Identify the sport from the page itself and route only to that sport's schema, counter, archive, and model: NBA, CBA, and football remain independent.
5. Verify source event ID, competition, kickoff, home team and away team against the page header and team links.
6. Preserve opening/current odds independently, including bookmaker, market, period, both prices and raw source row. Follow bookmaker detail links when a full odds timeline is required.
7. For basketball, normalize handicap to the home-team perspective: negative means home gives points; positive means home receives. Cross-check at least two independent page elements.
8. For football, use data/football/mapping/titan007-field-mapping.md and data/football/converter/football_normalizer.py. Preserve source line and quoted side; convert Asian handicap to the home-team perspective only after verifying the quoted side. Negative home_line means home gives; positive means home receives. Football 1X2 is home/draw/away. Goals totals, half-time markets, corners and cards remain separate.
9. If any handicap direction is uncertain or contradictory, set direction_verified=false and block prediction/archive; never guess.
10. Normalize absent values to null. Never treat editorial tips/recommendations as model features or ground-truth labels.
11. Validate against the matching sport's JSON Schema. Failed identity or market validation blocks archive and prediction.
12. Check for duplicates before allocating the next sequence number from that sport's own data directory. Then create an immutable record under that sport's records directory.
13. Only after successful archive write/read-back may the assistant say the record was saved. Extraction-only requests do not write, allocate IDs, or run predictions.
14. Run only the matching sport's model. Never reuse another sport's training samples, fitted parameters, prediction history, or calibration.

## User-facing trigger
The user must open the page and issue the command in ChatGPT. The page is not continuously scraped in the background. If the intended page is not available or the user has changed tabs, ask them to open the intended event page.

## Current runtime boundary
This is a ChatGPT-orchestrated workflow: browser read, extraction, conversion, validation, GitHub archive write, and model call are separate steps. GitHub Actions do not automatically receive browser tab contents. No browser credentials, GitHub tokens, or user secrets belong in this repository.

## Safety and data integrity
- Do not archive prior NBA/CBA demonstration pages or the football page 3041413 (Sydney FC vs Perth Glory) unless the user explicitly asks to archive that match. These were field-coverage tests only.
- Keep a raw snapshot reference where the platform provides one; otherwise retain extracted raw text or state that a raw HTML snapshot was unavailable.
- Idempotency key: sport + competition + source match ID + capture purpose. A repeated command must not silently create duplicate training examples.
- Keep pre-match snapshots immutable. Settlement and review are separate append-only records.
- Distinguish source fields, normalized fields, model-derived fields and externally enriched data.
