"""Run the isolated NBA V11 chronological score-model bake-off."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from app.train_history import load_cached_games
from app.v11_research import build_pregame_score_examples, compare_score_regressors

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(ROOT / "data" / "training" / "completed-games-cache.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "data" / "training" / "v11-score-bakeoff.json"))
    args = parser.parse_args()
    games = load_cached_games(args.cache, "nba")
    x, yh, ya, dates = build_pregame_score_examples(games, include_elo=False)
    x_elo, yh_elo, ya_elo, dates_elo = build_pregame_score_examples(games, include_elo=True)
    if len(x) < 300 or len(x_elo) != len(x):
        raise RuntimeError(f"invalid leakage-safe examples: base={len(x)}, elo={len(x_elo)}")
    split = int(len(x) * 0.8)
    base_report = compare_score_regressors(x, yh, ya, split)
    elo_report = compare_score_regressors(x_elo, yh_elo, ya_elo, split)
    report = {"base_17_features": base_report, "elo_augmented_20_features": elo_report}
    report.update({
        "sport": "nba",
        "model_track": "NBA-V11-EXPERIMENTAL",
        "source": "committed completed-games-cache.jsonl",
        "n_examples": int(len(x)),
        "first_test_event": dates[split],
        "last_test_event": dates[-1],
        "base_feature_count": int(x.shape[1]),\n        "elo_augmented_feature_count": int(x_elo.shape[1]),
        "same_timestamp_policy": "all games with identical timestamps are forecast before any result at that timestamp is added to team history",
        "market_validation": "NOT_AVAILABLE: score outcomes only; no historical spread/total odds labels in this experiment",
    })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
