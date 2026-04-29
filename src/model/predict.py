"""
Prediction module.

Loads trained models and produces win probabilities with factor-by-factor
importance breakdowns.
"""

from __future__ import annotations

import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.data.fetchers import NBADataFetcher
from src.data.models import PredictionResult
from src.features.builder import FeatureBuilder

logger = logging.getLogger(__name__)

_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
_XGB_MODEL_PATH = _MODEL_DIR / "xgb_model.pkl"
_LR_MODEL_PATH = _MODEL_DIR / "lr_model.pkl"

# Map feature name prefixes to human-readable factor names
_FACTOR_GROUPS = {
    "record_diff_": "Team Record",
    "injury_diff_": "Injury Impact",
    "target_": "Season Target",
    "od_diff_": "Offense/Defense",
    "is_team_a_home": "Home Court",
    "home_court_": "Home Court",
    "ps_diff_": "Playstyle",
    "playstyle_cluster_": "Playstyle",
    "player_diff_": "Player Stats",
    "matchup_": "Defensive Matchups",
}


class Predictor:
    """
    Loads a trained model and predicts win probabilities.

    Usage:
        pred = Predictor()
        result = pred.predict_game("BOS", "LAL", home_team="BOS")
        print(f"BOS win prob: {result.team_a_win_prob:.1%}")
    """

    def __init__(
        self,
        model_type: str = "xgboost",
        fetcher: Optional[NBADataFetcher] = None,
        season: str = "2024-25",
    ):
        """
        Parameters
        ----------
        model_type : str
            "xgboost" or "logistic_regression"
        """
        self.model_type = model_type
        self.model = None
        self.scaler = None  # only used by LR
        self.feature_columns: list[str] = []
        self.fetcher = fetcher or NBADataFetcher()
        self.builder = FeatureBuilder(fetcher=self.fetcher, season=season)
        self.season = season
        self._load_model()

    def _load_model(self) -> None:
        """Load the trained model from disk."""
        if self.model_type == "xgboost":
            path = _XGB_MODEL_PATH
        else:
            path = _LR_MODEL_PATH

        if not path.exists():
            logger.warning(
                f"Model file not found at {path}. "
                f"Run `python scripts/train_model.py` first."
            )
            return

        with open(path, "rb") as f:
            data = pickle.load(f)

        self.model = data["model"]
        self.feature_columns = data.get("feature_columns", [])
        self.scaler = data.get("scaler", None)
        logger.info(f"Loaded {self.model_type} model from {path}")

    def predict_game(
        self,
        team_a_abbr: str,
        team_b_abbr: str,
        home_team: str,
    ) -> PredictionResult:
        """
        Predict win probability for a matchup.

        Parameters
        ----------
        team_a_abbr : str
            Abbreviation for team A.
        team_b_abbr : str
            Abbreviation for team B.
        home_team : str
            Abbreviation of the home team.

        Returns
        -------
        PredictionResult with probabilities and factor breakdown.
        """
        if self.model is None:
            raise RuntimeError(
                "No trained model loaded. Run training first: "
                "python scripts/train_model.py"
            )

        # Build feature vector
        raw_features = self.builder.build(
            team_a_abbr=team_a_abbr,
            team_b_abbr=team_b_abbr,
            home_team=home_team,
        )

        # Align with training feature columns
        feature_vector = self._align_features(raw_features)

        # Predict
        X = np.array([list(feature_vector.values())])

        if self.scaler is not None:
            X = self.scaler.transform(X)

        proba = self.model.predict_proba(X)[0]
        # proba[0] = P(away wins) = P(team_a loses if team_a is home)
        # proba[1] = P(home wins) = P(team_a wins if team_a is home)

        is_a_home = home_team.upper() == team_a_abbr.upper()
        if is_a_home:
            team_a_prob = float(proba[1])
        else:
            team_a_prob = float(proba[0])

        team_b_prob = 1.0 - team_a_prob

        # Factor breakdown
        contributions = self._compute_factor_contributions(
            feature_vector, raw_features
        )

        team_a_id = self.fetcher.get_team_id(team_a_abbr) or 0
        team_b_id = self.fetcher.get_team_id(team_b_abbr) or 0

        return PredictionResult(
            team_a_id=team_a_id,
            team_a_abbr=team_a_abbr,
            team_b_id=team_b_id,
            team_b_abbr=team_b_abbr,
            home_team=home_team,
            team_a_win_prob=team_a_prob,
            team_b_win_prob=team_b_prob,
            factor_contributions=contributions,
            model_version=self.model_type,
            timestamp=datetime.now().isoformat(),
        )

    def _align_features(self, raw: dict[str, float]) -> dict[str, float]:
        """
        Align raw features to the training column order.

        Missing features get 0.0; extra features are dropped.
        """
        if not self.feature_columns:
            # No column info — just use raw features as-is
            return raw

        aligned = {}
        for col in self.feature_columns:
            aligned[col] = raw.get(col, 0.0)
        return aligned

    def _compute_factor_contributions(
        self,
        aligned_features: dict[str, float],
        raw_features: dict[str, float],
    ) -> dict[str, float]:
        """
        Compute a factor-level importance breakdown.

        Groups individual features into their factor category and
        uses feature importances (for XGBoost) or coefficients (for LR)
        to estimate each factor's contribution.
        """
        contributions: dict[str, float] = {}

        # Get feature importances
        if hasattr(self.model, "feature_importances_"):
            # XGBoost / tree model
            importances = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            # Logistic Regression
            importances = np.abs(self.model.coef_[0])
        else:
            return contributions

        feature_names = list(aligned_features.keys())
        if len(importances) != len(feature_names):
            return contributions

        # Group by factor
        factor_importance: dict[str, float] = {}
        for fname, imp in zip(feature_names, importances):
            group = "Other"
            for prefix, factor_name in _FACTOR_GROUPS.items():
                if fname.startswith(prefix) or fname == prefix:
                    group = factor_name
                    break
            factor_importance[group] = factor_importance.get(group, 0.0) + imp

        # Normalize to sum to 1
        total = sum(factor_importance.values()) or 1.0
        contributions = {k: v / total for k, v in factor_importance.items()}

        return contributions

    def predict_today(self) -> list[PredictionResult]:
        """
        Predict all games scheduled for today.
        """
        games = self.fetcher.fetch_schedule_today()
        if not games:
            logger.info("No games scheduled today.")
            return []

        all_teams = self.fetcher.get_all_teams()
        id_to_abbr = {t["id"]: t["abbreviation"] for t in all_teams}

        results: list[PredictionResult] = []
        for game in games:
            home_abbr = id_to_abbr.get(game.home_team_id, "")
            away_abbr = id_to_abbr.get(game.away_team_id, "")

            if not home_abbr or not away_abbr:
                logger.warning(f"Could not resolve teams for game {game.game_id}")
                continue

            try:
                result = self.predict_game(
                    team_a_abbr=home_abbr,
                    team_b_abbr=away_abbr,
                    home_team=home_abbr,
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to predict {home_abbr} vs {away_abbr}: {e}")

        return results
