"""
Model training pipeline.

Trains two models:
1. Logistic Regression (interpretable baseline)
2. XGBoost (primary, higher accuracy)

Uses historical game results (3-5 seasons) with feature vectors
from the FeatureBuilder.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from src.data.fetchers import NBADataFetcher
from src.features.builder import FeatureBuilder

logger = logging.getLogger(__name__)

_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
_XGB_MODEL_PATH = _MODEL_DIR / "xgb_model.pkl"
_LR_MODEL_PATH = _MODEL_DIR / "lr_model.pkl"

# Seasons to use for training
DEFAULT_TRAINING_SEASONS = [
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
]


def train_models(
    seasons: Optional[list[str]] = None,
    max_games_per_season: Optional[int] = None,
    save: bool = True,
) -> dict:
    """
    Train both Logistic Regression and XGBoost models on historical data.

    Parameters
    ----------
    seasons : list[str], optional
        Which seasons to use. Defaults to 5 seasons (2020-21 to 2024-25).
    max_games_per_season : int, optional
        Limit games per season (useful for testing/debugging).
    save : bool
        Whether to save models to disk.

    Returns
    -------
    dict with training metrics for both models.
    """
    seasons = seasons or DEFAULT_TRAINING_SEASONS
    fetcher = NBADataFetcher()
    builder = FeatureBuilder(fetcher=fetcher)

    logger.info(f"Training on seasons: {seasons}")

    # ==================================================================
    # 1. Collect training data
    # ==================================================================
    all_features: list[dict[str, float]] = []
    all_labels: list[int] = []  # 1 = home team (team_a) wins, 0 = away wins

    import time as _time

    for season_idx, season in enumerate(seasons):
        logger.info(f"Fetching game results for {season}...")

        # Cool-down between seasons to avoid API rate-limiting
        if season_idx > 0:
            logger.info("  Cooling down 10s between seasons...")
            _time.sleep(10)

        try:
            games = fetcher.fetch_game_results(season)
        except Exception as e:
            logger.warning(f"  Failed to fetch games for {season}: {e}. Skipping season.")
            continue

        if max_games_per_season:
            games = games[:max_games_per_season]

        logger.info(f"  Found {len(games)} games, building features...")

        season_count = 0
        for i, game in enumerate(games):
            if not game.is_completed:
                continue

            try:
                features = builder.build_for_game(
                    home_team_id=game.home_team_id,
                    away_team_id=game.away_team_id,
                    season=season,
                )
                if features is None:
                    continue

                label = 1 if game.home_win else 0
                all_features.append(features)
                all_labels.append(label)
                season_count += 1

            except Exception as e:
                logger.debug(f"  Skipped game {game.game_id}: {e}")
                continue

            if (i + 1) % 100 == 0:
                logger.info(f"  Processed {i + 1}/{len(games)} games...")

        logger.info(f"  Season {season}: {season_count} valid samples collected")

    if len(all_features) < 50:
        logger.error(
            f"Only {len(all_features)} training samples — not enough to train. "
            f"Need at least 50 games with valid features."
        )
        return {"error": "insufficient_data", "n_samples": len(all_features)}

    # Convert to DataFrame
    df = pd.DataFrame(all_features)
    y = np.array(all_labels)

    # Handle any NaN / inf values
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    logger.info(f"Training data: {len(df)} games, {len(df.columns)} features")
    logger.info(f"  Home win rate: {y.mean():.3f}")

    # ==================================================================
    # 2. Train Logistic Regression (baseline)
    # ==================================================================
    logger.info("Training Logistic Regression...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df.values)

    lr_model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_scores = cross_val_score(lr_model, X_scaled, y, cv=cv, scoring="accuracy")
    lr_logloss = cross_val_score(
        lr_model, X_scaled, y, cv=cv, scoring="neg_log_loss"
    )

    lr_model.fit(X_scaled, y)

    logger.info(
        f"  LR Accuracy: {lr_scores.mean():.4f} ± {lr_scores.std():.4f}"
    )
    logger.info(
        f"  LR Log-Loss: {-lr_logloss.mean():.4f} ± {lr_logloss.std():.4f}"
    )

    # ==================================================================
    # 3. Train XGBoost (primary)
    # ==================================================================
    xgb_metrics = {}
    xgb_model = None

    if HAS_XGBOOST:
        logger.info("Training XGBoost...")

        xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.1,
            random_state=42,
            eval_metric="logloss",
            use_label_encoder=False,
        )

        # XGBoost doesn't need scaling
        xgb_scores = cross_val_score(xgb_model, df.values, y, cv=cv, scoring="accuracy")
        xgb_logloss = cross_val_score(
            xgb_model, df.values, y, cv=cv, scoring="neg_log_loss"
        )

        xgb_model.fit(df.values, y)

        logger.info(
            f"  XGB Accuracy: {xgb_scores.mean():.4f} ± {xgb_scores.std():.4f}"
        )
        logger.info(
            f"  XGB Log-Loss: {-xgb_logloss.mean():.4f} ± {xgb_logloss.std():.4f}"
        )

        xgb_metrics = {
            "accuracy": float(xgb_scores.mean()),
            "accuracy_std": float(xgb_scores.std()),
            "log_loss": float(-xgb_logloss.mean()),
            "log_loss_std": float(xgb_logloss.std()),
        }
    else:
        logger.warning("XGBoost not installed — skipping. Install with: pip install xgboost")

    # ==================================================================
    # 4. Save models
    # ==================================================================
    if save:
        _MODEL_DIR.mkdir(parents=True, exist_ok=True)

        # Save LR model + scaler
        with open(_LR_MODEL_PATH, "wb") as f:
            pickle.dump({
                "model": lr_model,
                "scaler": scaler,
                "feature_columns": list(df.columns),
            }, f)
        logger.info(f"Logistic Regression saved to {_LR_MODEL_PATH}")

        # Save XGBoost model
        if xgb_model is not None:
            with open(_XGB_MODEL_PATH, "wb") as f:
                pickle.dump({
                    "model": xgb_model,
                    "feature_columns": list(df.columns),
                }, f)
            logger.info(f"XGBoost saved to {_XGB_MODEL_PATH}")

    # ==================================================================
    # 5. Return metrics
    # ==================================================================
    results = {
        "n_samples": len(df),
        "n_features": len(df.columns),
        "home_win_rate": float(y.mean()),
        "logistic_regression": {
            "accuracy": float(lr_scores.mean()),
            "accuracy_std": float(lr_scores.std()),
            "log_loss": float(-lr_logloss.mean()),
            "log_loss_std": float(lr_logloss.std()),
        },
    }
    if xgb_metrics:
        results["xgboost"] = xgb_metrics

    return results
