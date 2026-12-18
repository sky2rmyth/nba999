import unittest
from validate_record import validate_record


class RecordSchemaTests(unittest.TestCase):
    def valid_record(self):
        return {
            "schema_version": "football-v9.1", "record_id": None, "sport": "football",
            "source": {"provider": "test", "match_id": "test-1", "url": None, "raw_snapshot_available": False},
            "match": {"competition": "Test League", "season": None, "round": None, "kickoff_utc": None,
                      "timezone": None, "home_team": {"name": "Home"}, "away_team": {"name": "Away"}},
            "capture": {"captured_at_utc": "2026-12-18T00:00:00Z", "purpose": "extraction_test",
                        "source_updated_at": None, "direction_verified": True},
            "markets": {"one_x_two": [], "asian_handicap": [], "goals_total": [], "half_time": {},
                        "corners": [], "cards": [], "other": []},
            "teams": {"home": {}, "away": {}}, "features": {},
            "prediction": {"model_version": None, "status": "not_run"}
        }

    def test_valid_minimal_record(self):
        self.assertEqual(validate_record(self.valid_record()), [])

    def test_invalid_sport_rejected(self):
        record = self.valid_record()
        record["sport"] = "basketball"
        self.assertTrue(validate_record(record))

    def test_unverified_handicap_is_rejected_by_record_guard(self):
        record = self.valid_record()
        record["markets"]["asian_handicap"] = [{
            "bookmaker": "Book", "period": "full_time", "phase": "current", "home_line": -0.5,
            "home_price": 1.9, "away_price": 1.9, "source_line": "半球", "direction_verified": False
        }]
        self.assertTrue(validate_record(record))


if __name__ == "__main__":
    unittest.main()
