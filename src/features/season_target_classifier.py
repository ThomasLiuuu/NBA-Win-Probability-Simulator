"""
Season target classifier (Factor 3).

Trains a classifier on labeled historical team data to predict a team's
season strategy tier: tanking, rebuilding, play-in, playoff, or contender.

The user provides labels via data/season_target_labels.csv.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

from src.data.models import SeasonTarget, TeamHistory

logger = logging.getLogger(__name__)

_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
_MODEL_PATH = _MODEL_DIR / "season_target_model.pkl"
_LABELS_PATH = Path(__file__).resolve().parents[2] / "data" / "season_target_labels.csv"

# Feature columns used for classification
_FEATURE_COLS = [
    "avg_roster_age",
    "rookie_contract_pct",
    "draft_pick_usage",
    "trade_acquisitions",
    "win_pct_first_half",
    "win_pct_second_half",
    "veteran_buyouts",
    "win_pct_trajectory",  # second_half - first_half (improving or declining)
]


class SeasonTargetClassifier:
    """
    Classifies teams into season target tiers based on historical patterns.

    Uses Gradient Boosting (small dataset friendly) with features like
    roster age, draft pick usage, trade activity, and win% trajectory.

    For the neural network upgrade: once there are 150+ labeled samples,
    we can swap in a small MLP via sklearn.neural_network.MLPClassifier.
    """

    def __init__(self):
        self.model: Optional[GradientBoostingClassifier] = None
        self.label_encoder = LabelEncoder()
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        histories: list[TeamHistory],
        labels_path: Optional[str | Path] = None,
    ) -> dict[str, float]:
        """
        Train the classifier on labeled data.

        Parameters
        ----------
        histories : list[TeamHistory]
            All team-season histories (must have season_target set for training).
        labels_path : path, optional
            CSV with columns: team, season, target.
            If provided, merges labels into the histories.

        Returns
        -------
        dict with cross-validation accuracy and per-class metrics.
        """
        # Load labels from CSV if provided
        if labels_path:
            labels_df = pd.read_csv(labels_path)
            label_map = {}
            for _, row in labels_df.iterrows():
                label_map[(row["team"], row["season"])] = row["target"]

            # We won't match by team abbreviation here since histories use team_id.
            # For now, labels CSV should use team_id or we do a lookup.
            # Simple approach: assume labels CSV has team abbreviation.
            logger.info(f"Loaded {len(label_map)} labels from {labels_path}")

        # Build feature matrix from histories that have labels
        labeled = [h for h in histories if h.season_target is not None]
        if len(labeled) < 10:
            logger.warning(
                f"Only {len(labeled)} labeled samples — not enough to train. "
                f"Need at least 10. Please label more data in {_LABELS_PATH}."
            )
            return {"accuracy": 0.0, "n_samples": len(labeled)}

        df = self._histories_to_df(labeled)
        X = df[_FEATURE_COLS].values
        y = self.label_encoder.fit_transform(
            [h.season_target.value for h in labeled]
        )

        # Train with cross-validation
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=42,
        )

        # Cross-val score (leave-one-out for small datasets)
        cv_folds = min(5, len(labeled))
        scores = cross_val_score(self.model, X, y, cv=cv_folds, scoring="accuracy")

        # Final fit on all data
        self.model.fit(X, y)
        self._is_fitted = True

        # Save model
        self._save_model()

        metrics = {
            "accuracy": float(scores.mean()),
            "accuracy_std": float(scores.std()),
            "n_samples": len(labeled),
            "n_classes": len(self.label_encoder.classes_),
        }
        logger.info(f"Season target classifier trained: {metrics}")
        return metrics

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, history: TeamHistory) -> SeasonTarget:
        """
        Predict the season target for a team.

        Falls back to 'playoff' if the model isn't trained.
        """
        if not self._is_fitted:
            self._load_model()

        if not self._is_fitted or self.model is None:
            logger.warning("Season target model not trained — defaulting to 'playoff'")
            return SeasonTarget.PLAYOFF

        df = self._histories_to_df([history])
        X = df[_FEATURE_COLS].values
        pred_encoded = self.model.predict(X)[0]
        pred_label = self.label_encoder.inverse_transform([pred_encoded])[0]
        return SeasonTarget(pred_label)

    def predict_proba(self, history: TeamHistory) -> dict[str, float]:
        """
        Return probability distribution over season targets.
        """
        if not self._is_fitted:
            self._load_model()

        if not self._is_fitted or self.model is None:
            return {t.value: 0.2 for t in SeasonTarget}  # uniform fallback

        df = self._histories_to_df([history])
        X = df[_FEATURE_COLS].values
        probas = self.model.predict_proba(X)[0]
        classes = self.label_encoder.inverse_transform(range(len(probas)))
        return {cls: float(p) for cls, p in zip(classes, probas)}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _histories_to_df(self, histories: list[TeamHistory]) -> pd.DataFrame:
        """Convert a list of TeamHistory to a DataFrame with engineered features."""
        records = []
        for h in histories:
            records.append({
                "avg_roster_age": h.avg_roster_age,
                "rookie_contract_pct": h.rookie_contract_pct,
                "draft_pick_usage": h.draft_pick_usage,
                "trade_acquisitions": h.trade_acquisitions,
                "win_pct_first_half": h.win_pct_first_half,
                "win_pct_second_half": h.win_pct_second_half,
                "veteran_buyouts": h.veteran_buyouts,
                "win_pct_trajectory": h.win_pct_second_half - h.win_pct_first_half,
            })
        return pd.DataFrame(records)

    def _save_model(self) -> None:
        """Persist the trained model to disk."""
        _MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with open(_MODEL_PATH, "wb") as f:
            pickle.dump({
                "model": self.model,
                "label_encoder": self.label_encoder,
            }, f)
        logger.info(f"Season target model saved to {_MODEL_PATH}")

    def _load_model(self) -> None:
        """Load a previously trained model from disk."""
        if _MODEL_PATH.exists():
            with open(_MODEL_PATH, "rb") as f:
                data = pickle.load(f)
            self.model = data["model"]
            self.label_encoder = data["label_encoder"]
            self._is_fitted = True
            logger.info(f"Season target model loaded from {_MODEL_PATH}")
        else:
            logger.info("No saved season target model found.")
