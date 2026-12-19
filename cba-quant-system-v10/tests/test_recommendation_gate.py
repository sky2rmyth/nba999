import unittest
from app.recommendation_gate import wilson_lower_bound, evaluate_direction, choose_binary_market

class RecommendationGateTests(unittest.TestCase):
    def test_wilson_is_below_observed_rate(self):
        self.assertLess(wilson_lower_bound(80,100), .80)
    def test_always_selects_higher_probability_side(self):
        r=choose_binary_market(probability_a=.42,label_a="HOME",label_b="AWAY")
        self.assertEqual(r["direction"],"AWAY")
        self.assertEqual(r["selected"]["status"],"DIRECTIONAL_LEAN_ONLY")
    def test_no_odds_means_not_formal_recommendation(self):
        r=evaluate_direction(probability=.90,decimal_odds=None,calibrated=True,
                             calibration_n=100,calibration_wins=90)
        self.assertEqual(r["status"],"DIRECTIONAL_LEAN_ONLY")
        self.assertFalse(r["checks"]["market_edge"])
    def test_high_rate_alone_not_enough_without_calibration(self):
        r=evaluate_direction(probability=.80,decimal_odds=1.8,
                             calibration_n=100,calibration_wins=90)
        self.assertEqual(r["status"],"DIRECTIONAL_LEAN_ONLY")
        self.assertFalse(r["checks"]["calibrated"])
    def test_bad_probability_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_direction(probability=1.2,decimal_odds=2.0)

if __name__ == "__main__":
    unittest.main()
