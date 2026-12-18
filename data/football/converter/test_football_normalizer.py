import unittest
from football_normalizer import normalize_home_handicap, normalize_total_line, parse_asian_handicap_line, convert_handicap

class NormalizerTests(unittest.TestCase):
    def test_home_gives(self):
        self.assertEqual(normalize_home_handicap(-0.5, "home", direction_verified=True), -0.5)
    def test_away_perspective_inverts(self):
        self.assertEqual(normalize_home_handicap(-0.5, "away", direction_verified=True), 0.5)
    def test_unverified_direction_blocks(self):
        with self.assertRaises(ValueError):
            normalize_home_handicap(-0.5, "home", direction_verified=False)
    def test_chinese_handicap_labels(self):
        self.assertEqual(parse_asian_handicap_line("半/一"), 0.75)
        self.assertEqual(parse_asian_handicap_line("一球"), 1.0)
        self.assertEqual(parse_asian_handicap_line("一/球半"), 1.25)
    def test_split_total(self):
        self.assertEqual(normalize_total_line("2.5/3"), (2.75, "2.5/3"))
    def test_convert_chinese_home_handicap(self):
        row = convert_handicap(
            "TestBook", "半/一", 0.90, 1.00, quoted_team="home",
            direction_verified=True, phase="current"
        )
        self.assertEqual(row["home_line"], -0.75)
    def test_away_quoted_side_inverts(self):
        row = convert_handicap(
            "TestBook", "半/一", 0.90, 1.00, quoted_team="away",
            direction_verified=True, phase="current"
        )
        self.assertEqual(row["home_line"], 0.75)
    def test_invalid_handicap_phase_blocks(self):
        with self.assertRaises(ValueError):
            convert_handicap("Book", "半球", 1.9, 1.9, quoted_team="home", direction_verified=True, phase="live")

    def test_invalid_handicap_period_blocks(self):
        with self.assertRaises(ValueError):
            convert_handicap("Book", "半球", 1.9, 1.9, quoted_team="home", direction_verified=True, phase="current", period="corners")

    def test_invalid_quoted_side_blocks(self):
        with self.assertRaises(ValueError):
            convert_handicap("Book", "半球", 1.9, 1.9, quoted_team="unknown", direction_verified=True, phase="current")

    def test_audit_metadata(self):
        row = convert_handicap("Book", -0.75, 1.9, 1.95, quoted_team="home",
                               direction_verified=True, phase="current")
        self.assertEqual(row["home_line"], -0.75)
        self.assertTrue(row["direction_verified"])

if __name__ == "__main__":
    unittest.main()
