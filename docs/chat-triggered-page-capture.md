# Chat-triggered Titan007 page capture

## Operator workflow
1. The user opens the target Titan007 pre-game analysis page in the connected browser.
2. The user sends the exact request: `提取页面并分析` (or explicitly asks for extraction only).
3. ChatGPT reads the currently selected/open tab using the connected browser context. It must not assume that a page URL alone proves the page contents were read.
4. Identify the sport from the page itself and route only to that sport's schema, counter, archive, and model. NBA and CBA are separate. Football is not handled by this NBA/CBA capture contract.
5. Extract the event header and verify event ID, league, match date, home team and away team against the page header/team links.
6. Extract opening/current odds independently. Preserve bookmaker, market, period, both prices and raw source row. Follow bookmaker detail links when a full odds timeline is required.
7. Normalize basketball handicap to the HOME team perspective: negative means home gives points; positive means home receives points. Cross-check at least two independent page elements. If the direction is uncertain or contradictory, stop and ask; never guess.
8. Normalize missing/absent values to null. Never treat the page's editorial tip/recommendation as a model feature or ground-truth label.
9. Validate the normalized record against the league JSON Schema. If required identity/market fields fail validation, do not archive or predict.
10. Allocate the next sequence number from that league's own `data/<league>/sequence.json`, increment only for a new archived event record, then create an immutable record under `data/<league>/records/`.
11. Only after successful archive write/read-back may the assistant say the record was saved. If the user asked for extraction only, do not write, assign an archive number, or run prediction.
12. Run only the matching league's model. Never import or reuse another league's fitted parameters, training data, prediction history, or calibration.

## User-facing trigger
The user does need to open the page and issue the command in ChatGPT. The page is not continuously scraped in the background. A future request can use the currently selected page; if the page is not available or the user has changed tabs, ask them to open the intended event page.

## Current runtime boundary
This is a ChatGPT-orchestrated workflow: browser read, extraction, validation, GitHub archive write, and model call happen as separate steps. The GitHub Actions workflows do not automatically receive the browser tab contents. No browser credentials, GitHub tokens, or user secrets belong in this repository.

## Safety and data integrity
- Do not archive the CBA page 743760 (Jiangsu vs Liaoning) or the NBA demonstration page unless the user explicitly asks to archive that match. Those were field-coverage tests only.
- Keep a raw snapshot reference where the platform provides one; otherwise retain the extracted raw text in the record or note that a raw HTML snapshot was unavailable.
- Use idempotency: before creating a record, check whether the same league + source match ID + capture purpose already exists. A repeated command must not silently create duplicate training examples.
- Keep pre-game snapshots immutable. Settlement and review are separate append-only records.
- Distinguish page fields from model-derived fields and from externally enriched data.
