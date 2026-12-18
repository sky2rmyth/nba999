"""Load bundled CC0 OpenFootball results with conservative date-only cutoffs."""
from __future__ import annotations
import csv
from pathlib import Path


def load_bundled_history(competition_id: str, before: str, data_dir: str|None=None) -> list[dict]:
    """Return only same-competition matches dated strictly before the target local date.

    OpenFootball supplies a calendar date but not a reliable timezone-aware kickoff.
    Therefore every match on the target calendar date is excluded from pre-match history.
    """
    root=Path(data_dir) if data_dir else Path(__file__).resolve().parents[1]/"data"
    cutoff_date=before[:10]
    rows=[]; seen=set()
    for path in sorted(root.glob("openfootball-results-*.csv")):
        with path.open(newline="",encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("source_id")!="openfootball_football_json_cc0":
                    continue
                if row.get("competition_id")!=competition_id:
                    continue
                event_time=row.get("event_time","")
                if len(event_time)<10 or event_time[:10]>=cutoff_date:
                    continue
                if not row.get("home_score") or not row.get("away_score"):
                    continue
                event_id=row.get("event_id")
                if not event_id or event_id in seen:
                    continue
                seen.add(event_id)
                rows.append({"sport":"football","competition_id":competition_id,
                    "event_id":event_id,"event_time":event_time,
                    "home_team":row["home_team"],"away_team":row["away_team"],
                    "home_score":int(row["home_score"]),"away_score":int(row["away_score"])})
    return sorted(rows,key=lambda x:(x["event_time"],x["event_id"]))
