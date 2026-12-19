"""Two-sided and three-way football market evaluation."""
from __future__ import annotations
import math


def remove_vig(odds: list[float]) -> list[float]:
    if not odds or any(x is None or x <= 1 for x in odds):
        raise ValueError("all decimal odds must be greater than 1")
    raw = [1/x for x in odds]
    total = sum(raw)
    return [x/total for x in raw]


def _evaluate(probabilities: list[float], odds: list[float],
              labels: list[str], *, min_edge: float, min_ev: float) -> dict:
    fair = remove_vig(odds)
    sides = []
    for label, p, price, market_p in zip(labels, probabilities, odds, fair):
        ev = p * (price - 1) - (1-p)
        edge = p - market_p
        sides.append({"selection": label, "probability": p, "odds": price,
                      "fair_market_probability": market_p, "edge": edge,
                      "expected_value": ev})
    qualified = [s for s in sides if s["edge"] >= min_edge and s["expected_value"] >= min_ev]
    chosen = max(qualified, key=lambda s: s["expected_value"]) if qualified else None
    return {"decision": chosen["selection"] if chosen else "NO_BET",
            "reason": "edge and EV thresholds met" if chosen else "no side meets both thresholds",
            "sides": sides}


def evaluate_1x2(sim: dict, home_odds: float, draw_odds: float, away_odds: float,
                 *, min_edge: float = .02, min_ev: float = .01) -> dict:
    return _evaluate([sim["home_win_probability"], sim["draw_probability"],
                      sim["away_win_probability"]],
                     [home_odds, draw_odds, away_odds], ["HOME", "DRAW", "AWAY"],
                     min_edge=min_edge, min_ev=min_ev)


def evaluate_two_way(prob_a: float, prob_b: float, odds_a: float, odds_b: float,
                     labels: tuple[str, str], *, push: float = 0.0,
                     min_edge: float = .02, min_ev: float = .01) -> dict:
    if abs(prob_a + prob_b + push - 1) > 1e-6:
        raise ValueError("probabilities including push must sum to one")
    if not 0 <= push < 1:
        raise ValueError("invalid push probability")
    # Compare conditional win probability against no-vig market probability;
    # EV uses unconditional probability and assigns zero return to a push.
    cond = [prob_a/(1-push), prob_b/(1-push)]
    fair = remove_vig([odds_a, odds_b])
    sides = []
    for label, p, cp, price, mp in zip(labels, [prob_a, prob_b], cond,
                                       [odds_a, odds_b], fair):
        sides.append({"selection":label, "probability":p, "push_probability":push,
                      "conditional_probability":cp, "odds":price,
                      "fair_market_probability":mp, "edge":cp-mp,
                      "expected_value":p*(price-1)-(1-p-push)})
    qualified = [s for s in sides if s["edge"] >= min_edge and s["expected_value"] >= min_ev]
    chosen = max(qualified, key=lambda s:s["expected_value"]) if qualified else None
    return {"decision":chosen["selection"] if chosen else "NO_BET",
            "reason":"edge and EV thresholds met" if chosen else "no side meets both thresholds",
            "sides":sides}


def split_quarter_line(line: float) -> tuple[float, ...]:
    """Split Asian .25/.75 lines into adjacent half-goal lines."""
    doubled = round(line * 2)
    if abs(line * 2 - doubled) < 1e-9:
        return (float(line),)
    quarter = round(line * 4)
    if abs(line * 4 - quarter) > 1e-8 or quarter % 2 == 0:
        raise ValueError("line must be an integer, half, or quarter line")
    lower = math.floor(line * 2) / 2
    return float(lower), float(lower + 0.5)


def evaluate_total(sim: dict, line: float, odds_over: float, odds_under: float,
                   *, min_edge: float = .02, min_ev: float = .01) -> dict:
    matrix = sim["score_matrix"]
    parts = split_quarter_line(line)
    over = under = push = 0.0
    fraction = 1/len(parts)
    for h, row in enumerate(matrix):
        for a, mass in enumerate(row):
            total = h+a
            for part in parts:
                if total > part: over += mass*fraction
                elif total < part: under += mass*fraction
                else: push += mass*fraction
    result = evaluate_two_way(over, under, odds_over, odds_under, ("OVER","UNDER"),
                                push=push, min_edge=min_edge, min_ev=min_ev)
    result.update({
        "line": float(line),
        "line_parts": list(parts),
        "over_win_probability": over,
        "under_win_probability": under,
        "push_probability": push,
        "line_source": "captured_match_market",
    })
    return result


def evaluate_asian_handicap(sim: dict, line: float, odds_home: float, odds_away: float,
                            *, min_edge: float = .02, min_ev: float = .01) -> dict:
    # Split quarter-goal Asian lines into adjacent half-lines.
    parts = [line] if abs(line*2-round(line*2)) < 1e-9 else [line-.25, line+.25]
    matrix = sim["score_matrix"]
    outcomes = {"HOME": [0.0,0.0,0.0], "AWAY": [0.0,0.0,0.0]} # win, push, loss
    for h,row in enumerate(matrix):
        for a,mass in enumerate(row):
            for side in ("HOME","AWAY"):
                fraction = 1/len(parts)
                for handicap in parts:
                    margin = (h-a+handicap) if side=="HOME" else (a-h-handicap)
                    if margin > 1e-9: outcomes[side][0] += mass*fraction
                    elif abs(margin) <= 1e-9: outcomes[side][1] += mass*fraction
                    else: outcomes[side][2] += mass*fraction
    # Evaluate net full-stake EV including half-win/half-loss outcomes.
    # Quarter-lines have split stakes; expose push-equivalent probability and net EV.
    sides=[]
    for side,price in (("HOME",odds_home),("AWAY",odds_away)):
        win,push,loss=outcomes[side]
        ev=win*(price-1)-loss
        conditional_win=win/(win+loss) if win+loss else 0
        sides.append({"selection":side,"probability":win,"push_probability":push,
                      "loss_probability":loss,"conditional_probability":conditional_win,
                      "odds":price,"expected_value":ev,"edge":None,
                      "fair_market_probability":None})
    # Avoid an invalid no-vig edge for Asian quarter settlements; require positive EV
    # plus a minimum conditional edge versus the two-way no-vig reference.
    fair=remove_vig([odds_home,odds_away])
    for s,mp in zip(sides,fair):
        s["fair_market_probability"]=mp
        s["edge"]=s["conditional_probability"]-mp
    eligible=[s for s in sides if s["edge"]>=min_edge and s["expected_value"]>=min_ev]
    selected=max(eligible,key=lambda x:x["expected_value"]) if eligible else None
    return {"decision":selected["selection"] if selected else "NO_BET",
            "reason":"edge and EV thresholds met" if selected else "no side meets both thresholds",
            "sides":sides}
