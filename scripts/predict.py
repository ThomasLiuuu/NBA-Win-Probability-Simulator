"""
CLI for predicting NBA game outcomes.

Usage:
    # Predict a specific matchup
    python scripts/predict.py BOS LAL --home BOS

    # Predict all of today's games
    python scripts/predict.py --today

    # Use logistic regression instead of XGBoost
    python scripts/predict.py BOS LAL --home BOS --model lr
"""

import argparse
import logging
import sys
from pathlib import Path

# Fix Windows console encoding for special characters
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.predict import Predictor
from src.data.models import PredictionResult


def print_prediction(result: PredictionResult) -> None:
    """Pretty-print a single prediction."""
    home_marker_a = " (HOME)" if result.home_team.upper() == result.team_a_abbr.upper() else ""
    home_marker_b = " (HOME)" if result.home_team.upper() == result.team_b_abbr.upper() else ""

    # Determine favorite
    fav = result.team_a_abbr if result.team_a_win_prob > 0.5 else result.team_b_abbr
    fav_prob = max(result.team_a_win_prob, result.team_b_win_prob)

    print(f"\n+{'-' * 56}+")
    print(f"|  {result.team_a_abbr}{home_marker_a}  vs  {result.team_b_abbr}{home_marker_b}".ljust(57) + "|")
    print(f"+{'-' * 56}+")

    # Win probability bar
    bar_len = 40
    a_bar = int(result.team_a_win_prob * bar_len)
    b_bar = bar_len - a_bar

    print(f"|  {result.team_a_abbr}: {result.team_a_win_prob:>6.1%}  {'#' * a_bar}{'.' * b_bar}  {result.team_b_win_prob:>6.1%} :{result.team_b_abbr}  |")
    print(f"|  Predicted winner: {fav} ({fav_prob:.1%})".ljust(57) + "|")

    # Factor breakdown
    if result.factor_contributions:
        print(f"+{'-' * 56}+")
        print(f"|  Factor Contributions:".ljust(57) + "|")

        sorted_factors = sorted(
            result.factor_contributions.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        for factor, weight in sorted_factors:
            bar = "#" * int(weight * 30)
            line = f"|    {factor:<22} {weight:>5.1%}  {bar}"
            print(line.ljust(57) + "|")

    print(f"+{'-' * 56}+")


def main():
    parser = argparse.ArgumentParser(description="Predict NBA game outcomes")
    parser.add_argument(
        "teams",
        nargs="*",
        help="Team abbreviations (e.g. BOS LAL)",
    )
    parser.add_argument(
        "--home",
        type=str,
        help="Home team abbreviation",
    )
    parser.add_argument(
        "--today",
        action="store_true",
        help="Predict all of today's games",
    )
    parser.add_argument(
        "--model",
        choices=["xgboost", "xgb", "logistic_regression", "lr"],
        default="xgboost",
        help="Which model to use",
    )
    parser.add_argument(
        "--season",
        default="2024-25",
        help="NBA season (e.g. 2024-25)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    # Normalize model type
    model_type = args.model
    if model_type in ("xgb",):
        model_type = "xgboost"
    elif model_type in ("lr",):
        model_type = "logistic_regression"

    predictor = Predictor(model_type=model_type, season=args.season)

    print("\n" + "=" * 58)
    print("  NBA WIN PROBABILITY PREDICTOR")
    print("=" * 58)

    if args.today:
        # Predict all of today's games
        results = predictor.predict_today()
        if not results:
            print("\n  No games scheduled today.")
        else:
            print(f"\n  {len(results)} game(s) today:\n")
            for result in results:
                print_prediction(result)
    else:
        # Predict a specific matchup
        if len(args.teams) != 2:
            parser.error("Provide exactly 2 team abbreviations (e.g. BOS LAL)")

        team_a, team_b = args.teams[0].upper(), args.teams[1].upper()
        home = (args.home or team_a).upper()

        result = predictor.predict_game(
            team_a_abbr=team_a,
            team_b_abbr=team_b,
            home_team=home,
        )
        print_prediction(result)


if __name__ == "__main__":
    main()
