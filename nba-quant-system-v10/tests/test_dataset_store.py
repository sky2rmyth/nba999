import hashlib
import tempfile
import unittest
from pathlib import Path

from app.dataset_store import DatasetStore


class DatasetStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = DatasetStore(Path(self.tmp.name) / "nba.sqlite")
        self.snapshot = {
            "snapshot_id": "snap-001", "sport": "nba", "competition": "NBA",
            "event_id": "game-001", "event_time": "2026-12-20T00:00:00Z",
            "captured_at": "2026-12-19T12:00:00Z", "home_team": "Home",
            "away_team": "Away", "markets": [], "missing_fields": [],
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_raw_content_hash_is_saved(self):
        raw = "<html>market line</html>"
        digest = self.store.save_snapshot(self.snapshot, raw)
        self.assertEqual(digest, hashlib.sha256(raw.encode()).hexdigest())
        with self.store.connect() as db:
            row = db.execute("SELECT raw_content,raw_sha256 FROM page_snapshots").fetchone()
        self.assertEqual(row["raw_content"], raw)
        self.assertEqual(row["raw_sha256"], digest)

    def test_snapshot_is_immutable_duplicate_rejected(self):
        self.store.save_snapshot(self.snapshot)
        with self.assertRaises(Exception):
            self.store.save_snapshot(self.snapshot)

    def test_prediction_requires_matching_snapshot_sport(self):
        self.store.save_snapshot(self.snapshot)
        p = {"prediction_id":"p-1","snapshot_id":"snap-001","sport":"cba",
             "model_name":"CBA-V10","model_version":"10.0","market":"total",
             "selection":"under","line":220.5,"decision":"NO_BET"}
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.store.save_prediction(p)

    def test_prediction_and_settlement_export(self):
        self.store.save_snapshot(self.snapshot)
        p = {"prediction_id":"p-1","snapshot_id":"snap-001","sport":"nba",
             "model_name":"NBA-V10","model_version":"10.0","market":"total",
             "selection":"under","line":220.5,"decision":"NO_BET",
             "simulation_runs":10000,"random_seed":7}
        self.store.save_prediction(p)
        self.store.settle("p-1", "push", 110, 110)
        out = Path(self.tmp.name) / "train.jsonl"
        self.assertEqual(self.store.export_jsonl(out), 1)
        self.assertIn('"status":"push"', out.read_text(encoding="utf-8"))
        self.assertEqual(self.store.dataset_counts(), {"snapshots":1,"predictions":1,"settlements":1})

    def test_football_rejected_from_basketball_store(self):
        bad = dict(self.snapshot, snapshot_id="soc-1", sport="football")
        with self.assertRaisesRegex(ValueError, "nba or cba"):
            self.store.save_snapshot(bad)


if __name__ == "__main__":
    unittest.main()
