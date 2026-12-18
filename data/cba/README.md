# CBA V9 archive

CBA-only records and counter. Validate records with `schemas/cba_v9.schema.json`.

- `sequence.json`: CBA archive sequence only.
- `records/`: immutable per-match capture JSON files.
- Preserve competition type (regular season, cup, preseason, playoffs) and CBA-specific foreign-player fields when available.
- No NBA or football records may be written here.
