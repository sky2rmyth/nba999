"""Turn verified final-score files into immutable settlements for pregame events."""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
SPORT = "football"
from app.evaluation import settle_football

def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def append_event(event: dict, data_dir: Path) -> dict:
    if str(event.get("sport", "")).lower() != SPORT:
        raise ValueError(f"{SPORT} ledger rejects other sports")
    kind = event.get("event_type")
    if kind == "prediction":
        required = ("prediction_id", "snapshot_id", "model_version", "market", "selection", "decision", "simulation")
        missing = [k for k in required if event.get(k) is None]
        if missing: raise ValueError("prediction missing: " + ", ".join(missing))
        sim = event["simulation"]
        if not isinstance(sim, dict) or int(sim.get("runs", 0)) <= 0 or sim.get("seed") is None:
            raise ValueError("simulation must include positive runs and a reproducible seed")
        if not isinstance(event.get("recommendations"), list):
            raise ValueError("recommendations must be a list, including explicit PASS decisions")
        key = event.get("event_id") or f"prediction:{event['prediction_id']}"
        path = data_dir / "prediction-ledger.jsonl"
    elif kind == "settlement":
        required = ("prediction_id", "status", "home_score", "away_score")
        missing = [k for k in required if event.get(k) is None]
        if missing: raise ValueError("settlement missing: " + ", ".join(missing))
        if event["status"] not in {"win", "loss", "push", "half_win", "half_loss", "void"}:
            raise ValueError("invalid settlement status")
        key = event.get("event_id") or f"settlement:{event['prediction_id']}:{event['status']}:{event['home_score']}:{event['away_score']}"
        path = data_dir / "settlement-ledger.jsonl"
    else:
        raise ValueError("event_type must be prediction or settlement")
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line); existing[item["ledger_event_id"]] = canonical(item)
    record = dict(event, ledger_event_id=str(key))
    encoded = canonical(record)
    if str(key) in existing:
        if existing[str(key)] != encoded: raise ValueError("event_id collision: existing ledger event differs")
        return {"status": "duplicate_ignored", "event_type": kind, "ledger_event_id": str(key), "added": 0}
    with path.open("a", encoding="utf-8", newline="\n") as f: f.write(encoded + "\n")
    return {"status": "appended", "event_type": kind, "ledger_event_id": str(key), "added": 1}

def _norm_team(x):
    return re.sub(r"[ \t\r\n·.()（）_-]+", "", str(x or "")).casefold()

def _same_team(left, right):
    a, b = _norm_team(left), _norm_team(right)
    return bool(a and b and (a == b or (len(a) >= 4 and a in b) or (len(b) >= 4 and b in a)))

def _match(pred, result):
    keys = {str(result.get("match_number") or ""), str(result.get("match_id") or ""), str(result.get("event_id") or "")}
    pkeys = {str(pred.get("match_number") or ""), str(pred.get("match_id") or ""), str(pred.get("event_id") or "")}
    if not (keys - {""}) & (pkeys - {""}):
        # NBA Titan event id is prefixed into snapshot/event ids.
        snap = str(pred.get("snapshot_id") or "")
        if not any(k and k in snap for k in keys): return False
    return (_same_team(pred.get("home_team"), result.get("home_team"))
            and _same_team(pred.get("away_team"), result.get("away_team")))

def _football_selection(market, label, home, away):
    s = str(label or "")
    if market == "1x2":
        if "平" in s or "DRAW" in s.upper(): return "DRAW", None
        if "主胜" in s or "HOME" in s.upper() or home in s: return "HOME", None
        if "客胜" in s or "AWAY" in s.upper() or away in s: return "AWAY", None
        return None, None
    if market == "asian_handicap":
        side = "HOME" if ("HOME" in s.upper() or home in s) else "AWAY" if ("AWAY" in s.upper() or away in s) else None
        if not side: return None, None
        nums = re.findall(r"([+-]?[0-9]+(?:[.][0-9]+)?)", s)
        raw = float(nums[-1]) if nums else None
        return side, raw
    if market == "total":
        upper = s.upper()
        side = "UNDER" if ("UNDER" in upper or "小" in s) else "OVER" if ("OVER" in upper or "大" in s) else None
        nums = re.findall(r"(?<![A-Za-z])([0-9]+(?:[.][0-9]+)?)", s)
        return side, (float(nums[-1]) if nums else None)
    return None, None

def settle_result(result: dict, root: Path) -> dict:
    if str(result.get("sport", "")).lower() != SPORT: raise ValueError("result sport mismatch")
    if str(result.get("status", "")).lower() != "final": raise ValueError("only status=final can be settled")
    if not result.get("source_url") or not result.get("verified_at"): raise ValueError("source_url and verified_at are required")
    score = result.get("final_score") or {}
    hs, aw = score.get("home"), score.get("away")
    if hs is None or aw is None or int(hs) < 0 or int(aw) < 0: raise ValueError("valid final_score.home/away required")
    hs, aw = int(hs), int(aw)
    pred_dir = root / "data" / "events" / "predictions"
    settle_dir = root / "data" / "events" / "settlements"
    settle_dir.mkdir(parents=True, exist_ok=True)
    created = []
    matched_predictions = 0
    feedback_matches = 0
    pred_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(pred_dir.glob("*.json")):
        event_doc = json.loads(path.read_text(encoding="utf-8"))
        nested = event_doc.get("prediction") if isinstance(event_doc.get("prediction"), dict) else {}
        pred = dict(nested)
        pred.update({k: v for k, v in event_doc.items()
                     if k not in {"prediction", "event_type", "event_id"}})
        if not _match(pred, result): continue
        matched_predictions += 1
        pid = str(pred.get("prediction_id") or path.stem)
        home, away = pred.get("home_team"), pred.get("away_team")
        common_fields = {"event_type":"settlement","sport":SPORT,"prediction_id":pid,
            "match_number":pred.get("match_number"),"match_id":pred.get("match_id") or pred.get("event_id"),
            "snapshot_id":pred.get("snapshot_id"),"home_team":home,"away_team":away,
            "home_score":hs,"away_score":aw,"source_url":result["source_url"],
            "verified_at":result["verified_at"],"result_source":result.get("result_source"),
            "result_id":result.get("result_id"),"model_version":pred.get("model_version"),
            "predicted_at":pred.get("predicted_at") or pred.get("forecast_created_at"),
            "official_decision":pred.get("decision"),"probability_source":pred.get("simulation",{}).get("source")}
        if SPORT in {"nba","cba"}:
            market = pred.get("market")
            label = pred.get("selection") if pred.get("selection") not in (None,"NO_BET","PASS") else pred.get("diagnostic_candidate")
            if not label: continue
            upper = str(label).upper()
            selection = next((x for x in ("HOME","AWAY","OVER","UNDER") if upper.startswith(x)), None)
            if not selection: continue
            line = pred.get("line")
            if line is None: continue
            status = settle_prediction(market, selection, float(line), hs, aw)
            item = dict(common_fields, event_id=f"settlement:{pid}:{selection}:{line}:{hs}:{aw}",
                market=market,selection=selection,line=float(line),status=status,
                training_role="official_selection" if pred.get("selection") not in (None,"NO_BET","PASS") else "diagnostic_candidate",
                production_calibration_eligible=False)
            target = settle_dir / (re.sub(r"[^A-Za-z0-9_.-]","_",item["event_id"]) + ".json")
            if not target.exists(): target.write_text(canonical(item)+"\n",encoding="utf-8"); created.append(target.name)
        else:
            params = ((pred.get("simulation") or {}).get("parameters") or {})
            recs = pred.get("recommendations") or pred.get("market_decisions") or []
            for idx, rec in enumerate(recs):
                market = rec.get("market") or pred.get("market")
                label = rec.get("selection") or rec.get("lean") or pred.get("selection") or pred.get("diagnostic_candidate")
                selection, parsed_line = _football_selection(market, label, home, away)
                if not selection: continue
                line = rec.get("line", pred.get("line"))
                if market == "asian_handicap" and parsed_line is not None:
                    line = parsed_line if selection == "HOME" else -parsed_line
                elif line is None and market == "asian_handicap":
                    line = rec.get("normalized_home_line", params.get("handicap_home_line", params.get("handicap_home_line_reference")))
                if market == "total" and parsed_line is not None:
                    line = parsed_line
                elif line is None and market == "total":
                    line = params.get("total_line", params.get("total_line_reference"))
                if market in {"asian_handicap","total"} and line is None: continue
                status = settle_football(market, selection, float(line) if line is not None else None, hs, aw)
                item = dict(common_fields,event_id=f"settlement:{pid}:{idx}:{selection}:{line}:{hs}:{aw}",
                    market=market,selection=selection,line=(float(line) if line is not None else None),
                    status=status,decision=rec.get("decision"),probability=rec.get("model_probability"),
                    probability_components=rec.get("model_probability_components") or rec.get("probability_components"),
                    odds=rec.get("reference_decimal_odds") or rec.get("market_average_odds"),
                    training_role="recommendation_evaluation",production_calibration_eligible=False)
                target = settle_dir / (re.sub(r"[^A-Za-z0-9_.-]","_",item["event_id"]) + ".json")
                if not target.exists(): target.write_text(canonical(item)+"\n",encoding="utf-8"); created.append(target.name)

    # Older conversation-recovered samples may predate canonical prediction event files.
    # Only use this fallback when no canonical prediction event matched this result.
    if matched_predictions == 0:
        feedback_files = sorted((root / "data" / "training").glob("analysis-feedback-*.jsonl"))
        for feedback_path in feedback_files:
            for line_no, line in enumerate(feedback_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip(): continue
                try: row = json.loads(line)
                except json.JSONDecodeError: continue
                if str(row.get("sport", "")).lower() != SPORT or not _match(row, result): continue
                feedback_matches += 1
                for idx, rec in enumerate(row.get("markets") or []):
                    market = rec.get("market")
                    selection = str(rec.get("selection") or "").upper()
                    line_value = rec.get("line")
                    if market in {"spread", "total"} and line_value is not None and SPORT in {"nba", "cba"}:
                        status = settle_prediction(market, selection, float(line_value), hs, aw)
                    elif market == "1x2" and SPORT == "football":
                        actual = "HOME" if hs > aw else "AWAY" if aw > hs else "DRAW"
                        status = "win" if selection == actual else "loss"
                    elif market in {"asian_handicap", "total"} and SPORT == "football" and (market == "total" or line_value is not None):
                        status = settle_football(market, selection, float(line_value) if line_value is not None else None, hs, aw)
                    else:
                        continue
                    pid = str(row.get("match_id") or f"{SPORT}-feedback-{line_no}")
                    prediction_id = f"{pid}-{market}-{idx}"
                    item = {"event_type":"settlement","sport":SPORT,
                        "event_id":f"settlement:feedback:{prediction_id}:{hs}:{aw}",
                        "prediction_id":prediction_id,"match_id":pid,
                        "home_team":row.get("home_team"),"away_team":row.get("away_team"),
                        "home_score":hs,"away_score":aw,"market":market,"selection":selection,
                        "line":line_value,"status":status,"source_url":result["source_url"],
                        "verified_at":result["verified_at"],"result_source":result.get("result_source"),
                        "result_id":result.get("result_id"),"diagnostic_probability":rec.get("diagnostic_probability"),
                        "official_decision":rec.get("official_decision") or row.get("official_decision"),
                        "training_role":"recovered_feedback_sample","production_calibration_eligible":False,
                        "feedback_source_file":feedback_path.name,"feedback_line":line_no}
                    target = settle_dir / (re.sub(r"[^A-Za-z0-9_.-]","_",item["event_id"]) + ".json")
                    if not target.exists():
                        target.write_text(canonical(item)+"\n",encoding="utf-8")
                        created.append(target.name)
    return {"matched_predictions": matched_predictions, "feedback_matches": feedback_matches, "created": len(created), "files": created}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("event",nargs="?",type=Path)
    p.add_argument("--result",type=Path)
    p.add_argument("--data-dir",type=Path,default=Path(__file__).resolve().parents[1]/"data"/"history")
    a=p.parse_args()

    if a.result:
        root = Path(__file__).resolve().parents[1]
        payload = json.loads(a.result.read_text(encoding="utf-8"))
        results = payload.get("results") if isinstance(payload, dict) and isinstance(payload.get("results"), list) else [payload]
        summaries = [settle_result(item, root) for item in results]
        print(json.dumps({"results":len(results),"summaries":summaries,"created":sum(x.get("created",0) for x in summaries)},ensure_ascii=False))
        return
    if not a.event: p.error("provide event or --result")
    print(json.dumps(append_event(json.loads(a.event.read_text(encoding="utf-8")),a.data_dir),ensure_ascii=False))

if __name__=="__main__": main()
