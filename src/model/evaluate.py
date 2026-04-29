"""
Model evaluation module.

Provides back-testing, calibration analysis, and Brier score computation.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from src.data.fetchers import NBADataFetcher
from src.features.builder import FeatureBuilder
from src.model.predict import Predictor

logger = logging.getLogger(__name__)


def evaluate_on_season(
    season: str = "2024-25",
    model_type: str = "xgboost",
    max_games: Optional[int] = None,
) -> dict:
    """
    Evaluate the model on a full season of games (back-test).

    Returns accuracy, log-loss, AUC-ROC, Brier score, and calibration data.
    """
    fetcher = NBADataFetcher()
    predictor = Predictor(model_type=model_type, fetcher=fetcher, season=season)

    games = fetcher.fetch_game_results(season)
    if max_games:
        games = games[:max_games]

    all_teams = fetcher.get_all_teams()
    id_to_abbr = {t["id"]: t["abbreviation"] for t in all_teams}

    y_true = []
    y_prob = []
    correct = 0
    total = 0

    for game in games:
        if not game.is_completed:
            continue

        home_abbr = id_to_abbr.get(game.home_team_id)
        away_abbr = id_to_abbr.get(game.away_team_id)
        if not home_abbr or not away_abbr:
            continue

        try:
            result = predictor.predict_game(
                team_a_abbr=home_abbr,
                team_b_abbr=away_abbr,
                home_team=home_abbr,
            )
        except Exception as e:
            logger.debug(f"Skipped {home_abbr} vs {away_abbr}: {e}")
            continue

        actual_home_win = 1 if game.home_win else 0
        predicted_home_prob = result.team_a_win_prob

        y_true.append(actual_home_win)
        y_prob.append(predicted_home_prob)

        predicted_winner = home_abbr if predicted_home_prob > 0.5 else away_abbr
        actual_winner = home_abbr if game.home_win else away_abbr
        if predicted_winner == actual_winner:
            correct += 1
        total += 1

    if total == 0:
        return {"error": "no_games_evaluated"}

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob > 0.5).astype(int)

    metrics = {
        "n_games": total,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "auc_roc": float(roc_auc_score(y_true, y_prob)),
        "calibration": _compute_calibration(y_true, y_prob),
    }

    logger.info(f"Evaluation on {season}: {metrics['accuracy']:.1%} accuracy over {total} games")
    return metrics


def _compute_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict]:
    """
    Compute calibration data: for each probability bin, what fraction
    of games were actually won?

    A well-calibrated model should have actual_win_rate ≈ predicted_prob
    for each bin.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    calibration_data = []

    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue

        calibration_data.append({
            "bin_start": float(bins[i]),
            "bin_end": float(bins[i + 1]),
            "bin_center": float((bins[i] + bins[i + 1]) / 2),
            "predicted_prob": float(y_prob[mask].mean()),
            "actual_win_rate": float(y_true[mask].mean()),
            "n_games": int(mask.sum()),
        })

    return calibration_data


def print_evaluation_report(metrics: dict) -> None:
    """Pretty-print the evaluation results."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION REPORT")
    print("=" * 60)

    if "error" in metrics:
        print(f"  Error: {metrics['error']}")
        return

    print(f"  Games evaluated: {metrics['n_games']}")
    print(f"  Accuracy:        {metrics['accuracy']:.1%}")
    print(f"  Log-Loss:        {metrics['log_loss']:.4f}")
    print(f"  Brier Score:     {metrics['brier_score']:.4f}")
    print(f"  AUC-ROC:         {metrics['auc_roc']:.4f}")

    print("\n  Calibration:")
    print(f"  {'Predicted':>12}  {'Actual':>10}  {'N Games':>8}")
    print(f"  {'-' * 12}  {'-' * 10}  {'-' * 8}")
    for cal in metrics.get("calibration", []):
        print(
            f"  {cal['predicted_prob']:>11.1%}  "
            f"{cal['actual_win_rate']:>9.1%}  "
            f"{cal['n_games']:>8d}"
        )
    print("=" * 60)
