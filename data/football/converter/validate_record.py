"""Validate Football V9 records against the canonical JSON Schema."""
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schema" / "match_record.schema.json"


def validate_record(record: dict) -> list[str]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(record), key=lambda e: list(map(str, e.absolute_path)))
    return [f"{'.'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in errors]


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python validate_record.py <record.json>")
        return 2
    record_path = Path(sys.argv[1])
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Cannot read JSON record: {exc}")
        return 2
    errors = validate_record(record)
    if errors:
        print("INVALID Football V9 record:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("VALID Football V9 record")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
