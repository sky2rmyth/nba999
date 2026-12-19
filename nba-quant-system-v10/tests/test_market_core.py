import unittest
from app.market_core import home_spread_from_favorite, settle_spread, settle_total, simulate, no_vig_pair_probability

class MarketCoreTests(unittest.TestCase):
    def test_home_favorite_sign(self): self.assertEqual(home_spread_from_favorite("H","A","H",5.5),-5.5)
    def test_away_favorite_sign(self): self.assertEqual(home_spread_from_favorite("H","A","A",5.5),5.5)
    def test_spread_push(self): self.assertEqual(settle_spread(100,95,-5),"push")
    def test_spread_quarter_half_win(self): self.assertEqual(settle_spread(100,95,-4.75),"half_win")
    def test_total_over(self): self.assertEqual(settle_total(110,100,205.5,"OVER"),"win")
    def test_total_under(self): self.assertEqual(settle_total(95,95,190.25,"UNDER"),"half_win")
    def test_no_vig_sums_to_one(self):
        p=no_vig_pair_probability(1.9,1.9); self.assertAlmostEqual(sum(p),1)
    def test_simulation_reproducible(self):
        a=simulate(100,95,10,10,.1,-3,195,1000,7)
        b=simulate(100,95,10,10,.1,-3,195,1000,7)
        self.assertEqual(a,b)
        self.assertAlmostEqual(a.home_cover+a.away_cover,1,delta=.03)
        self.assertAlmostEqual(a.over+a.under,1,places=12)

if __name__=="__main__": unittest.main()
