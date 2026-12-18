"""Competition taxonomy and deterministic model routing for Football V10.

Never infer a competition from a team's name. Resolve from an explicit competition
name/code supplied by the page, then classify; unknown or ambiguous competitions
must be marked UNKNOWN and held from production recommendations.
"""
from __future__ import annotations
import re
import unicodedata
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Competition:
    competition_id: str
    canonical_name: str
    sport_scope: str
    tier1: str
    tier2: str
    region: str
    format: str
    model_key: str
    neutral_venue_default: bool
    home_advantage_profile: str
    notes: str


# Explicit aliases are intentionally curated; fuzzy name matching is prohibited.
COMPETITIONS = [
    Competition("ENG_PL","Premier League","club","LEAGUE","DOMESTIC_LEAGUE","England","league","league:ENG_PL",False,"home",""),
    Competition("ESP_LALIGA","La Liga","club","LEAGUE","DOMESTIC_LEAGUE","Spain","league","league:ESP_LALIGA",False,"home",""),
    Competition("GER_BUNDESLIGA","Bundesliga","club","LEAGUE","DOMESTIC_LEAGUE","Germany","league","league:GER_BUNDESLIGA",False,"home",""),
    Competition("ITA_SERIE_A","Serie A","club","LEAGUE","DOMESTIC_LEAGUE","Italy","league","league:ITA_SERIE_A",False,"home",""),
    Competition("FRA_LIGUE_1","Ligue 1","club","LEAGUE","DOMESTIC_LEAGUE","France","league","league:FRA_LIGUE_1",False,"home",""),
    Competition("ENG_CHAMPIONSHIP","Championship","club","LEAGUE","DOMESTIC_LEAGUE","England","league","league:ENG_CHAMPIONSHIP",False,"home",""),
    Competition("ENG_FA_CUP","FA Cup","club","DOMESTIC_CUP","DOMESTIC_CUP","England","knockout","cup:ENG_FA_CUP",False,"stage_dependent","Rotation and replay rules depend on season/round."),
    Competition("ESP_COPA_DEL_REY","Copa del Rey","club","DOMESTIC_CUP","DOMESTIC_CUP","Spain","mixed_knockout","cup:ESP_COPA_DEL_REY",False,"stage_dependent","Tie format varies by round/season."),
    Competition("GER_DFB_POKAL","DFB-Pokal","club","DOMESTIC_CUP","DOMESTIC_CUP","Germany","knockout","cup:GER_DFB_POKAL",False,"stage_dependent",""),
    Competition("UEFA_UCL","UEFA Champions League","club","CONTINENTAL_CLUB","EUROPE_CLUB","Europe","league_phase_and_knockout","continental:UEFA_UCL",False,"stage_dependent","League phase and knockout rounds have different incentives."),
    Competition("UEFA_UEL","UEFA Europa League","club","CONTINENTAL_CLUB","EUROPE_CLUB","Europe","league_phase_and_knockout","continental:UEFA_UEL",False,"stage_dependent",""),
    Competition("UEFA_UECL","UEFA Conference League","club","CONTINENTAL_CLUB","EUROPE_CLUB","Europe","league_phase_and_knockout","continental:UEFA_UECL",False,"stage_dependent",""),
    Competition("AFC_ELITE","AFC Champions League Elite","club","CONTINENTAL_CLUB","ASIA_CLUB","Asia","league_phase_and_knockout","continental:AFC_ELITE",False,"stage_dependent",""),
    Competition("AFC_CHALLENGE","AFC Champions League Two","club","CONTINENTAL_CLUB","ASIA_CLUB","Asia","league_phase_and_knockout","continental:AFC_CHALLENGE",False,"stage_dependent",""),
    Competition("FIFA_WORLD_CUP","FIFA World Cup","national_team","NATIONAL_TEAM_MAJOR","WORLD_CUP","World","groups_and_knockout","national:FIFA_WORLD_CUP",True,"neutral","Host and venue effects must be explicit per match."),
    Competition("UEFA_EURO","UEFA European Championship","national_team","NATIONAL_TEAM_MAJOR","CONTINENTAL_NATIONAL","Europe","groups_and_knockout","national:UEFA_EURO",True,"neutral",""),
    Competition("AFC_ASIAN_CUP","AFC Asian Cup","national_team","NATIONAL_TEAM_MAJOR","CONTINENTAL_NATIONAL","Asia","groups_and_knockout","national:AFC_ASIAN_CUP",True,"neutral",""),
    Competition("CONMEBOL_COPA_AMERICA","Copa América","national_team","NATIONAL_TEAM_MAJOR","CONTINENTAL_NATIONAL","South America","groups_and_knockout","national:CONMEBOL_COPA_AMERICA",True,"neutral",""),
    Competition("CAF_AFCON","Africa Cup of Nations","national_team","NATIONAL_TEAM_MAJOR","CONTINENTAL_NATIONAL","Africa","groups_and_knockout","national:CAF_AFCON",True,"neutral",""),
    Competition("FIFA_WORLD_CUP_QUAL","FIFA World Cup Qualifiers","national_team","NATIONAL_TEAM_QUALIFIER","QUALIFIER","World","qualifier","national_qualifier:FIFA_WORLD_CUP_QUAL",False,"home","Confederation and qualification round are additional dimensions."),
    Competition("UEFA_EURO_QUAL","UEFA European Qualifiers","national_team","NATIONAL_TEAM_QUALIFIER","QUALIFIER","Europe","qualifier","national_qualifier:UEFA_EURO_QUAL",False,"home",""),
    Competition("INT_FRIENDLY","International Friendly","national_team","NATIONAL_TEAM_FRIENDLY","FRIENDLY","World","friendly","national_friendly:INT_FRIENDLY",False,"contextual","Lineups and substitution patterns differ from competitive matches."),
]

ALIASES = {
 "england premier league":"ENG_PL","english premier league":"ENG_PL","epl":"ENG_PL","premier league":"ENG_PL",
 "la liga":"ESP_LALIGA","laliga":"ESP_LALIGA","spanish la liga":"ESP_LALIGA",
 "bundesliga":"GER_BUNDESLIGA","german bundesliga":"GER_BUNDESLIGA",
 "serie a":"ITA_SERIE_A","italian serie a":"ITA_SERIE_A","ligue 1":"FRA_LIGUE_1","french ligue 1":"FRA_LIGUE_1",
 "championship":"ENG_CHAMPIONSHIP","english championship":"ENG_CHAMPIONSHIP","efl championship":"ENG_CHAMPIONSHIP",
 "fa cup":"ENG_FA_CUP","the fa cup":"ENG_FA_CUP","copa del rey":"ESP_COPA_DEL_REY","dfb pokal":"GER_DFB_POKAL","german cup":"GER_DFB_POKAL",
 "uefa champions league":"UEFA_UCL","champions league":"UEFA_UCL","ucl":"UEFA_UCL",
 "uefa europa league":"UEFA_UEL","europa league":"UEFA_UEL","uel":"UEFA_UEL",
 "uefa conference league":"UEFA_UECL","conference league":"UEFA_UECL","uecl":"UEFA_UECL",
 "afc champions league elite":"AFC_ELITE","afc champions league":"AFC_ELITE","acl elite":"AFC_ELITE",
 "afc champions league two":"AFC_CHALLENGE","afc champions league 2":"AFC_CHALLENGE","acl2":"AFC_CHALLENGE",
 "fifa world cup":"FIFA_WORLD_CUP","world cup":"FIFA_WORLD_CUP","世界杯":"FIFA_WORLD_CUP",
 "uefa european championship":"UEFA_EURO","euro":"UEFA_EURO","euros":"UEFA_EURO","european championship":"UEFA_EURO","欧洲杯":"UEFA_EURO",
 "afc asian cup":"AFC_ASIAN_CUP","asian cup":"AFC_ASIAN_CUP","亚洲杯":"AFC_ASIAN_CUP",
 "copa america":"CONMEBOL_COPA_AMERICA","africa cup of nations":"CAF_AFCON","afcon":"CAF_AFCON",
 "fifa world cup qualifiers":"FIFA_WORLD_CUP_QUAL","world cup qualification":"FIFA_WORLD_CUP_QUAL","世界杯预选赛":"FIFA_WORLD_CUP_QUAL",
 "uefa european qualifiers":"UEFA_EURO_QUAL","euro qualifiers":"UEFA_EURO_QUAL","欧洲杯预选赛":"UEFA_EURO_QUAL",
 "international friendly":"INT_FRIENDLY","friendly":"INT_FRIENDLY","国际友谊赛":"INT_FRIENDLY",
}
BY_ID={x.competition_id:x for x in COMPETITIONS}


def _norm(value: str) -> str:
    value=unicodedata.normalize("NFKC",str(value)).casefold().strip()
    value=re.sub(r"[^\w\s]+"," ",value)
    return " ".join(value.split())


def classify_competition(name: str, *, competition_code: str|None=None) -> dict:
    if competition_code and competition_code.upper() in BY_ID:
        item=BY_ID[competition_code.upper()]
        return {**asdict(item),"classification_status":"VERIFIED_CODE","source_value":name}
    key=_norm(name)
    alias_map={_norm(k):v for k,v in ALIASES.items()}
    if key in alias_map:
        item=BY_ID[alias_map[key]]
        return {**asdict(item),"classification_status":"VERIFIED_ALIAS","source_value":name}
    return {"competition_id":"UNKNOWN","canonical_name":name,"sport_scope":"unknown",
            "tier1":"UNKNOWN","tier2":"UNKNOWN","region":"UNKNOWN","format":"UNKNOWN",
            "model_key":"NO_MODEL","neutral_venue_default":None,
            "home_advantage_profile":"UNKNOWN","notes":"Unmapped competition; do not route to a production model.",
            "classification_status":"UNRESOLVED","source_value":name}


def model_route(classification: dict, *, season: str|None=None,
                stage: str|None=None, leg: str|None=None) -> dict:
    if classification.get("classification_status")=="UNRESOLVED":
        return {"status":"HOLD","model_key":"NO_MODEL","reason":"competition not confidently classified"}
    return {"status":"ROUTED","model_key":classification["model_key"],
            "competition_id":classification["competition_id"],"season":season,
            "stage":stage,"leg":leg,"shared_algorithm":"football_dixon_coles",
            "parameter_scope":classification["model_key"],
            "requires_match_context":True}
