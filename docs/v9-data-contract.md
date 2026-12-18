# V9 Data Contract and Field Mapping

Repository: sky2rmyth/nba999  
Branch: v9-three-engine-rollout  
Storage: GitHub JSONL archives (not SQL/Supabase)  

## Files
- `schemas/nba_v9.schema.json`: NBA V9 normalized pre-game/settlement record contract.
- `schemas/cba_v9.schema.json`: CBA V9 contract, including CBA competition types and foreign-player fields.
- `mappings/titan007_nba_v9.mapping.json`: Titan007-to-NBA semantic field mapping.
- `mappings/titan007_cba_v9.mapping.json`: Titan007-to-CBA semantic field mapping.

## Storage boundary
NBA and CBA records must be written to separate JSONL paths and must use independent counters/IDs. Football remains untouched. Do not store test-only page reads as match records unless explicitly requested.

## Normalization
- Timestamps: ISO-8601 UTC; preserve source timestamp/timezone text.
- Handicap: home-team perspective; negative = home favored/giving points, positive = home underdog/receiving points. If source orientation is ambiguous, keep raw line and set normalized value to null until cross-checked.
- Odds: keep bookmaker, opening/current/history, market, and period as separate dimensions.
- Missing values: null, never guessed.
- Page recommendation text is not a model feature or training label.
- Pre-game features must be timestamped and limited to information available before tip-off.

## Important implementation boundary
These files define validation contracts and field mappings. They do not by themselves implement a page scraper, validate live payloads, write archive records, or connect the V9 engines. Those runtime integrations are a separate implementation step.
