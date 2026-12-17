import importlib.util
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

class EngineTests(unittest.TestCase):
    def test_football_probabilities_sum(self):
        m=load("football_v9","football-v9/engine.py")
        r=m.simulate(m.FootballInput(1.4,1.0,runs=10000))
        self.assertAlmostEqual(r["p_home"]+r["p_draw"]+r["p_away"],1,places=3)
        self.assertAlmostEqual(r["p_over"]+r["p_under"],1,places=3)
        self.assertAlmostEqual(r["p_asian_home_win"]+r["p_asian_home_push"]+r["p_asian_home_loss"],1,places=3)
    def test_nba_both_sides(self):
        m=load("nba_v9","nba-quant-system/app/v9_engine.py")
        r=m.simulate(m.NBAInput(112,108,220,-3.5,runs=10000))
        self.assertAlmostEqual(r["p_home_cover"]+r["p_away_cover"],1,places=6)
        self.assertAlmostEqual(r["p_over"]+r["p_under"],1,places=6)
    def test_cba_independent_namespace(self):
        m=load("cba_v9","cba-v9/engine.py")
        r=m.simulate(m.CBAInput(101,98,199,-2.5,runs=10000))
        self.assertEqual(r["model"],"CBA-V9")
        self.assertAlmostEqual(r["p_home_cover"]+r["p_away_cover"],1,places=6)

if __name__=="__main__": unittest.main()
