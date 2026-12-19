"""Titan007 football analysis-page parser for the observed company odds table.
The parser deliberately preserves raw rows and refuses to infer missing prices.
"""
from __future__ import annotations
from html.parser import HTMLParser
from datetime import datetime, timezone
import re

class _Tables(HTMLParser):
    def __init__(self):
        super().__init__(); self.tables=[]; self._table=-1; self._row=None; self._cell=None
    def handle_starttag(self,tag,attrs):
        if tag=="table":
            self.tables.append([]); self._table=len(self.tables)-1
        elif tag=="tr" and self._table>=0: self._row=[]
        elif tag in {"td","th"} and self._row is not None: self._cell=[]
    def handle_data(self,data):
        if self._cell is not None: self._cell.append(data.strip())
    def handle_endtag(self,tag):
        if tag in {"td","th"} and self._cell is not None:
            self._row.append(" ".join(x for x in self._cell if x)); self._cell=None
        elif tag=="tr" and self._row is not None:
            self.tables[self._table].append(self._row); self._row=None
        elif tag=="table": self._table=-1

def _number(value):
    try: return float(str(value).strip())
    except (TypeError,ValueError): return None

def _hk(value):
    n=_number(value)
    return None if n is None else round(1.0+n,6)

def _quarter(line):
    s=str(line).replace("*","").replace("受","").strip()
    mapping={"平手":0.0,"平/半":0.25,"半球":0.5,"半/一":0.75,"一球":1.0,
             "一/球半":1.25,"球半":1.5,"球半/两":1.75,"两球":2.0,
             "两/两球半":2.25,"两球半":2.5,"两球半/三":2.75,"三球":3.0}
    if s in mapping: return mapping[s]
    # Asian totals commonly appear as split lines, e.g. 2.5/3 = 2.75.
    m=re.fullmatch(r"(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)",s)
    if m: return (float(m.group(1))+float(m.group(2)))/2.0
    return _number(s)

def _line_value(value):
    n=_number(value)
    return n if n is not None else _quarter(value)

def _movement_rows(markets):
    grouped={}
    for item in markets:
        grouped.setdefault((item["source_company"],item["market"]),{})[item["timing"]]=item
    movements=[]
    for (company,market),pair in sorted(grouped.items()):
        opening,live=pair.get("opening"),pair.get("live")
        if not opening or not live: continue
        odds_keys=("odds_home","odds_draw","odds_away") if market=="1x2" else (
            ("odds_home","odds_away") if market=="asian_handicap" else ("odds_over","odds_under"))
        odds={}
        for key in odds_keys:
            before,after=opening.get(key),live.get(key)
            odds[key]={"opening":before,"live":after,
                       "delta":None if before is None or after is None else round(after-before,6)}
        movements.append({"source_company":company,"market":market,
            "line_opening":opening.get("line"),"line_live":live.get("line"),
            "line_changed":opening.get("line")!=live.get("line"),
            "odds":odds})
    return movements

def _home_line(raw):
    value=_quarter(raw)
    if value is None: return None
    # On this Titan007 page, a leading * marks the listed home team as receiving the handicap.
    # Positive values therefore mean home +handicap; negative values mean home -handicap.
    return value if "*" in str(raw) else -value

def _parse_date(text):
    m=re.search(r"(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\s+(\d{1,2}):(\d{2})",text)
    if not m: return None
    y,mo,d,h,mi=map(int,m.groups())
    return f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:00+08:00"

def parse_titan007_football_analysis(page_html: str, *, event_id: str,
        source_url: str, captured_at: str|None=None, snapshot_id: str|None=None) -> dict:
    parser=_Tables(); parser.feed(page_html)
    flat=" ".join(re.sub(r"<[^>]+>"," ",page_html).split())
    # Header order is grounded in the observed Titan007 analysis-page header.
    teams=re.search(r'alt="([^"]+)"[^>]*>.*?alt="([^"]+)"',page_html,re.S)
    # Prefer named team links if image alt metadata is absent.
    home=away=None
    title=re.search(r"<title>(.*?)</title>",page_html,re.S|re.I)
    if title:
        mt=re.search(r"([^<]+?)\s+VS\s+([^<]+?)\s*\(",title.group(1),re.I)
        if mt: home,away=mt.group(1).strip(),mt.group(2).strip()
    if not home and teams: home,away=teams.group(1),teams.group(2)
    if not home:
        m=re.search(r"([\w\u4e00-\u9fff .-]+)\s+VS\s+([\w\u4e00-\u9fff .-]+)",flat,re.I)
        if m: home,away=m.group(1).strip(),m.group(2).strip()
    if not home or not away: raise ValueError("unable to identify both teams from Titan007 page")
    comp_match=re.search(r"(英超|意甲|德甲|西甲|法甲|中超|欧冠|欧联|欧协联|英冠|足总杯|西乙|意乙)",flat)
    competition=comp_match.group(1) if comp_match else "unknown"
    event_time=_parse_date(flat)
    missing=[]
    if event_time is None: missing.append("event_time")
    if competition=="unknown": missing.append("competition")
    # Select the table whose first header row starts with company and contains 1X2/handicap groups.
    market_table=None
    for table in parser.tables:
        if table and any("公司" in c for c in table[0]) and any("欧洲指数" in c for c in table[0]):
            market_table=table; break
    if market_table is None:
        raise ValueError("Titan007 bookmaker odds table not found; dynamic odds payload may be missing")
    markets=[]; current_company=None
    for row in market_table[2:]:
        if not row: continue
        if row[0] not in {"初","即时","滚球"}:
            current_company=row[0]
            timing_cell=row[1] if len(row)>1 else ""
            if timing_cell not in {"初","即时","滚球"}: continue
            timing="opening" if timing_cell=="初" else "live"
            vals=row[2:]
            # Opening rows have company + timing prefix; remaining values map to 1X2, converted AH,
            # actual AH and totals. Preserve every cell verbatim.
            if len(vals)<12: continue
            one_x_two=vals[0:3]; ah=vals[6:9]; total=vals[9:12]
        else:
            if not current_company: continue
            timing="live" if row[0]=="即时" else "closing"
            vals=row[1:]
            if len(vals)<12: continue
            one_x_two=vals[0:3]; ah=vals[6:9]; total=vals[9:12]
        if any(_number(x) is None for x in one_x_two): continue
        for market, payload in (
            ("1x2",{"line":None,"odds_home":_number(one_x_two[0]),"odds_draw":_number(one_x_two[1]),"odds_away":_number(one_x_two[2])}),
            ("asian_handicap",{"line":_home_line(ah[1]),"raw_line":ah[1],"odds_home":_hk(ah[0]),"odds_away":_hk(ah[2]),"direction_verified":False}),
            ("total",{"line":_line_value(total[1]),"raw_line":total[1],"odds_over":_hk(total[0]),"odds_under":_hk(total[2])}),
        ):
            if market=="asian_handicap" and payload["line"] is None:
                missing.append("asian_handicap_line_parse"); continue
            if market=="total" and payload["line"] is None:
                missing.append("total_line"); continue
            markets.append({"market":market,"source_company":current_company,
                "source_label":f"Titan007:{current_company}","timing":timing,
                "period":"full_match","source_row":list(row),**payload})
    if not any(m["market"]=="asian_handicap" for m in markets): missing.append("asian_handicap_odds")
    if not any(m["market"]=="total" for m in markets): missing.append("total_odds")
    if not any(m["market"]=="1x2" for m in markets): missing.append("1x2_odds")
    missing.append("historical_results_not_extracted")
    return {"snapshot_id":snapshot_id or f"titan007-football-{event_id}-{(captured_at or datetime.now(timezone.utc).isoformat()).replace(':','').replace('-','')}",
      "sport":"football","competition":competition,"event_id":str(event_id),"event_time":event_time or "unknown",
      "captured_at":captured_at or datetime.now(timezone.utc).isoformat(),"home_team":home,"away_team":away,
      "source_url":source_url,"markets":markets,"market_movements":_movement_rows(markets),"historical_results":[],
      "missing_fields":sorted(set(missing)),"raw_excerpt":page_html[:20000]}
