#!/usr/bin/env python3
"""Collect CBA archived closing lines with the HoopsAPI free tier.
One schedule request plus at most nine game-detail requests per day.
Raw odds are stored only in the owner's private Supabase project.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://hoopsapi.com/api/v1"
UA = "nba999-cba-v10-private-collector/1.0"

def iso_now():
    return datetime.now(timezone.utc).isoformat()

def parse_time(value):
    if not value: return None
    try: return datetime.fromisoformat(str(value).replace("Z","+00:00")).astimezone(timezone.utc)
    except (TypeError,ValueError): return None

def validate_game_list(payload):
    if not isinstance(payload,dict) or not isinstance(payload.get("games"),list):
        raise ValueError("HoopsAPI CBA games response has no games array")
    rows=[]
    for game in payload["games"]:
        if not isinstance(game,dict) or game.get("game_id") is None: continue
        start=parse_time(game.get("start_time"))
        if not start: continue
        rows.append({"game_id":int(game["game_id"]),"competition":str(game.get("competition") or "CBA"),
          "start_time":start.isoformat(),"home":str(game.get("home") or ""),"away":str(game.get("away") or ""),
          "archived":False,"discovered_at":iso_now()})
    return rows

def is_archived(payload):
    return isinstance(payload,dict) and str(payload.get("status","")).lower()=="archived"

def http_json(url,headers,method="GET",body=None,timeout=45):
    data=None if body is None else json.dumps(body,separators=(",",":")).encode("utf-8")
    req=Request(url,data=data,headers=headers,method=method)
    try:
        with urlopen(req,timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8")),response.headers
    except HTTPError as exc:
        if exc.code==429: raise RuntimeError("RATE_LIMIT") from exc
        detail=exc.read(500).decode("utf-8","replace")
        raise RuntimeError(f"HTTP_{exc.code}: {detail}") from exc
    except (URLError,TimeoutError) as exc: raise RuntimeError(f"NETWORK_ERROR: {exc}") from exc

class Supabase:
    def __init__(self,url,key):
        self.url=url.rstrip("/")
        self.headers={"apikey":key,"Authorization":"Bearer "+key,"Content-Type":"application/json","Accept":"application/json"}
    def get(self,table,query):
        return http_json(self.url+"/rest/v1/"+table+"?"+query,self.headers)[0]
    def upsert(self,table,rows,conflict):
        if not rows:return
        h=dict(self.headers);h["Prefer"]="resolution=merge-duplicates,return=minimal"
        http_json(self.url+"/rest/v1/"+table+"?"+urlencode({"on_conflict":conflict}),h,"POST",rows)
    def patch(self,table,query,row):
        h=dict(self.headers);h["Prefer"]="return=minimal"
        http_json(self.url+"/rest/v1/"+table+"?"+query,h,"PATCH",row)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--max-details",type=int,default=9)
    ap.add_argument("--min-age-hours",type=float,default=4.0)
    args=ap.parse_args()
    if not 0<=args.max_details<=9: ap.error("--max-details must be between 0 and 9")
    api_key=os.getenv("HOOPSAPI_KEY","").strip()
    sb_url=os.getenv("SUPABASE_URL","").strip()
    sb_key=os.getenv("SUPABASE_KEY","").strip()
    missing=[n for n,v in (("HOOPSAPI_KEY",api_key),("SUPABASE_URL",sb_url),("SUPABASE_KEY",sb_key)) if not v]
    if missing:
        print("Missing required Actions secrets: "+", ".join(missing),file=sys.stderr);return 2
    sb=Supabase(sb_url,sb_key)
    ah={"Authorization":"Bearer "+api_key,"User-Agent":UA,"Accept":"application/json"}
    schedule,_=http_json(API+"/games?"+urlencode({"competition":"CBA"}),ah)
    discovered=validate_game_list(schedule)
    sb.upsert("cba_hoopsapi_game_ids",discovered,"game_id")
    cutoff=datetime.now(timezone.utc)-timedelta(hours=max(0,args.min_age_hours))
    pending=sb.get("cba_hoopsapi_game_ids","select=game_id,start_time,home,away&archived=eq.false&order=start_time.asc&limit=1000")
    candidates=[r for r in pending if parse_time(r.get("start_time")) and parse_time(r.get("start_time"))<=cutoff]
    fetched=archived=0;rate_limited=False
    for row in candidates[:args.max_details]:
        gid=int(row["game_id"])
        try: payload,_=http_json(API+f"/games/{gid}",ah)
        except RuntimeError as exc:
            if str(exc)=="RATE_LIMIT":rate_limited=True;break
            print(f"detail fetch failed for game_id={gid}: {exc}",file=sys.stderr);continue
        fetched+=1
        if not is_archived(payload):continue
        raw=json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(",",":"))
        record={"game_id":gid,"competition":str(payload.get("competition") or "CBA"),
          "start_time":payload.get("start_time") or row.get("start_time"),"home":payload.get("home") or row.get("home"),
          "away":payload.get("away") or row.get("away"),"archived_at":iso_now(),
          "raw_sha256":hashlib.sha256(raw.encode("utf-8")).hexdigest(),"raw_payload":payload}
        sb.upsert("cba_hoopsapi_archived_games",[record],"game_id")
        sb.patch("cba_hoopsapi_game_ids","game_id=eq."+str(gid),{"archived":True,"archived_at":record["archived_at"]})
        archived+=1;time.sleep(0.15)
    print(json.dumps({"sport":"cba","source":"HoopsAPI free tier","schedule_requests":1,
      "detail_requests":fetched,"total_hoopsapi_requests":1+fetched,"daily_free_limit":10,
      "schedule_games_discovered":len(discovered),"eligible_pending_games":len(candidates),
      "new_archived_games_saved":archived,"rate_limited":rate_limited,
      "raw_odds_storage":"private Supabase only; no raw odds in GitHub or public artifacts","run_at_utc":iso_now()},
      ensure_ascii=False,indent=2))
    return 0

if __name__=="__main__":raise SystemExit(main())
