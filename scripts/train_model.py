"""
Training entrypoint script.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --seasons 2022-23 2023-24 2024-25
    python scripts/train_model.py --max-games 50  # quick test
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.train import train_models, DEFAULT_TRAINING_SEASONS


def main():
    parser = argparse.ArgumentParser(description="Train NBA win probability models")
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=DEFAULT_TRAINING_SEASONS,
        help="Seasons to train on (e.g. 2022-23 2023-24 2024-25)",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Max games per season (for testing)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    print("=" * 60)
    print("NBA Win Probability Model — Training")
    print("=" * 60)
    print(f"Seasons: {args.seasons}")
    if args.max_games:
        print(f"Max games per season: {args.max_games}")
    print()

    results = train_models(
        seasons=args.seasons,
        max_games_per_season=args.max_games,
        save=True,
    )

    if "error" in results:
        print(f"\n[FAIL] Training failed: {results['error']}")
        print(f"   Samples collected: {results.get('n_samples', 0)}")
        return

    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)
    print(f"  Training samples: {results['n_samples']}")
    print(f"  Features:         {results['n_features']}")
    print(f"  Home win rate:    {results['home_win_rate']:.1%}")

    lr = results.get("logistic_regression", {})
    print(f"\n  Logistic Regression:")
    print(f"    Accuracy:  {lr.get('accuracy', 0):.1%} ± {lr.get('accuracy_std', 0):.1%}")
    print(f"    Log-Loss:  {lr.get('log_loss', 0):.4f}")

    xgb = results.get("xgboost", {})
    if xgb:
        print(f"\n  XGBoost:")
        print(f"    Accuracy:  {xgb.get('accuracy', 0):.1%} ± {xgb.get('accuracy_std', 0):.1%}")
        print(f"    Log-Loss:  {xgb.get('log_loss', 0):.4f}")

    print(f"\n[OK] Models saved to models/")


if __name__ == "__main__":
    main()
