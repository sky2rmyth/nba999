"""Cross-bookmaker consensus computed only for identical market lines."""
from __future__ import annotations
from statistics import median
from .decision import remove_vig


def aggregate_market_consensus(markets: list[dict]) -> list[dict]:
    groups={}
    for m in markets:
        key=(m.get("market"),m.get("line"),m.get("timing","live"))
        groups.setdefault(key,[]).append(m)
    output=[]
    for (market,line,timing),rows in groups.items():
        if market=="1x2":
            keys=("odds_home","odds_draw","odds_away")
        elif market in {"total","asian_handicap"}:
            keys=("odds_over","odds_under") if market=="total" else ("odds_home","odds_away")
        elif market=="btts":
            keys=("odds_yes","odds_no")
        else:
            continue
        valid=[r for r in rows if all(r.get(k) is not None and float(r[k])>1 for k in keys)]
        if len(valid)<2:
            output.append({"market":market,"line":line,"timing":timing,
                           "bookmaker_count":len(valid),"status":"INSUFFICIENT_BOOKS"})
            continue
        fair=[]
        for row in valid:
            fair.append(remove_vig([float(row[k]) for k in keys]))
        probs=[median([v[i] for v in fair]) for i in range(len(keys))]
        total=sum(probs)
        probs=[p/total for p in probs]
        output.append({"market":market,"line":line,"timing":timing,
                       "bookmaker_count":len(valid),"status":"CONSENSUS",
                       "selections":list(keys),"fair_probabilities":probs,
                       "probability_dispersion":[max(v[i] for v in fair)-min(v[i] for v in fair)
                                                 for i in range(len(keys))]})
    return output
