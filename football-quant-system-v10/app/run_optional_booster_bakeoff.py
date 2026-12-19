#!/usr/bin/env python3
"""Chronological optional XGBoost/LightGBM candidate comparison on OpenFootball CC0 results."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from app.v11_research import build_goal_regression_examples,compare_optional_boosters


def load_games(data_dir:Path):
    games=[]
    for path in sorted(data_dir.glob("openfootball-results-*.csv")):
        with path.open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                if row.get("home_score") in ("",None) or row.get("away_score") in ("",None): continue
                games.append({
                    "competition_id":row["competition_id"],
                    "event_id":row["event_id"],"event_time":row["event_time"],
                    "home_team":row["home_team"],"away_team":row["away_team"],
                    "home_score":int(row["home_score"]),"away_score":int(row["away_score"]),
                })
    return games


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",required=True)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    games=load_games(Path(args.data_dir))
    x,home,away,dates=build_goal_regression_examples(games)
    train_end=int(len(x)*0.8)
    report=compare_optional_boosters(x,home,away,train_end=train_end)
    report.update({"sport":"football","rows":int(len(x)),"first_event":dates[0],
                   "last_event":dates[-1],"data_source":"OpenFootball CC0",
                   "feature_contract":"competition-local 5/10-match form + Elo + home advantage"})
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
