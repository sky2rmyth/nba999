#!/usr/bin/env python3
"""Run optional XGBoost/LightGBM chronological holdout comparison for this sport."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from app.v11_research import build_pregame_score_examples, compare_optional_boosters


def load_games(path: Path, sport: str):
    rows=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        raw=json.loads(line)
        if raw.get("status") not in (None,"Final","final","completed") and raw.get("home_team_score") is None:
            continue
        home=raw.get("home_team_score",raw.get("home_score"))
        away=raw.get("visitor_team_score",raw.get("away_team_score",raw.get("away_score")))
        when=raw.get("datetime",raw.get("event_time",raw.get("date")))
        if home is None or away is None or not when: continue
        rows.append({
            "sport":sport,"datetime":when,"home_team":raw["home_team"],
            "visitor_team":raw.get("visitor_team",raw.get("away_team")),
            "home_team_score":float(home),"visitor_team_score":float(away),
        })
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",required=True)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    games=load_games(Path(args.cache),"sport")
    x,home,away,dates=build_pregame_score_examples(games,include_elo=True)
    train_end=int(len(x)*0.8)
    report=compare_optional_boosters(x,home,away,train_end=train_end)
    report.update({"sport":"sport","rows":int(len(x)),"first_event":dates[0],
                   "last_event":dates[-1],"data_source":"committed completed-game cache",
                   "feature_contract":"17 rolling score features + home Elo + away Elo + Elo home-win probability"})
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
