import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[2]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

class EngineTests(unittest.TestCase):
    def test_football_probabilities_sum(self):
        m=load("football_v9","football-v9/engine.py")
        r=m.predict(m.FootballInput("A","B",1.4,1.0))
        p=r["probabilities"]
        self.assertAlmostEqual(p["home_win"]+p["draw"]+p["away_win"],1,places=3)
        self.assertAlmostEqual(p["over"]+p["under"],1,places=3)
    def test_basketball_outputs_both_sides(self):
        m=load("nba_v9","nba-quant-system/app/v9_engine.py")
        x=m.BasketballInput("Home","Away",112,108,220,-3.5,simulations=10000)
        r=m.predict(x)
        p=r["probabilities"]
        self.assertAlmostEqual(p["home_cover"]+p["away_cover"],1,places=3)
        self.assertAlmostEqual(p["over"]+p["under"],1,places=3)
    def test_cba_independent_namespace(self):
        m=load("cba_v9","cba-v9/engine.py")
        x=m.CBAInput("主队","客队",101,98,199,-2.5,simulations=10000)
        r=m.predict(x)
        self.assertEqual(r["league"],"CBA")
        self.assertEqual(r["version"],"CBA-V9")

if __name__=="__main__": unittest.main()
