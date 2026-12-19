import json
import tempfile
import unittest
from pathlib import Path
from scripts.import_capture_to_ledger import import_capture

class CbaLedgerTests(unittest.TestCase):
    def capture(self):
        return {
            "snapshot_id":"snap-1","sport":"cba","competition":"CBA","event_id":"evt-1",
            "event_time":"2026-12-18T19:35:00+08:00","captured_at":"2026-12-18T11:08:00Z",
            "home_team":"主队","away_team":"客队","markets":[
                {"source_company":"BookA","market":"spread","period":"full_game","timing":"opening",
                 "raw_line":8.5,"line":-8.5,"home_odds":1.9,"away_odds":1.9,"direction_verified":True}
            ],
            "historical_results":[{"historical_event_id":"hist-1","home_team":"主队","away_team":"客队",
                                   "home_score":90,"away_score":80,"source_company":"BookA"}]
        }

    def test_import_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)
            first=import_capture(self.capture(),data)
            second=import_capture(self.capture(),data)
            self.assertEqual(first,{"snapshots_added":1,"observations_added":1,"historical_results_added":1})
            self.assertEqual(second,{"snapshots_added":0,"observations_added":0,"historical_results_added":0})
            self.assertEqual(len((data/"market-history"/"observations.jsonl").read_text().splitlines()),1)

    def test_rejects_other_sport(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload=self.capture(); payload["sport"]="nba"
            with self.assertRaises(ValueError):
                import_capture(payload,Path(tmp))

if __name__=="__main__": unittest.main()
