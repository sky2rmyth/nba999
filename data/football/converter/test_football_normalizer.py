import unittest
from football_normalizer import normalize_home_handicap, normalize_total_line, convert_handicap

class NormalizerTests(unittest.TestCase):
    def test_home_gives(self):
        self.assertEqual(normalize_home_handicap(-0.5, "home", direction_verified=True), -0.5)
    def test_away_perspective_inverts(self):
        self.assertEqual(normalize_home_handicap(-0.5, "away", direction_verified=True), 0.5)
    def test_unverified_direction_blocks(self):
        with self.assertRaises(ValueError):
            normalize_home_handicap(-0.5, "home", direction_verified=False)
    def test_split_total(self):
        self.assertEqual(normalize_total_line("2.5/3"), (2.75, "2.5/3"))
    def test_audit_metadata(self):
        row = convert_handicap("Book", -0.75, 1.9, 1.95, quoted_team="home",
                               direction_verified=True, phase="current")
        self.assertEqual(row["home_line"], -0.75)
        self.assertTrue(row["direction_verified"])

if __name__ == "__main__":
    unittest.main()
