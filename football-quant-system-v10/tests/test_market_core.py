import unittest
from app.market_core import home_asian_handicap_from_favorite, settle_asian_handicap, settle_total, settle_1x2, score_grid

class FootballMarketTests(unittest.TestCase):
    def test_home_favorite_sign(self): self.assertEqual(home_asian_handicap_from_favorite("H","A","H",.5),-.5)
    def test_away_favorite_sign(self): self.assertEqual(home_asian_handicap_from_favorite("H","A","A",.5),.5)
    def test_asian_push(self): self.assertEqual(settle_asian_handicap(2,1,-1),"push")
    def test_asian_half_win(self): self.assertEqual(settle_asian_handicap(2,1,-.75),"half_win")
    def test_total_quarter_half_loss(self): self.assertEqual(settle_total(1,1,2.25,"OVER"),"half_loss")
    def test_1x2(self): self.assertEqual(settle_1x2(1,1,"DRAW"),"win")
    def test_goal_grid_sums(self):
        p=score_grid(1.4,1.1)
        self.assertAlmostEqual(p["home"]+p["draw"]+p["away"],1,places=10)
        self.assertAlmostEqual(p["over_2_5"]+p["under_2_5"],1,places=10)
        self.assertAlmostEqual(p["btts_yes"]+p["btts_no"],1,places=10)

if __name__=="__main__": unittest.main()
