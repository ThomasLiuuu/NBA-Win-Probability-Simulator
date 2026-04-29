"""
Flask web application for the NBA Win Probability Dashboard.

Serves the ESPN-style frontend and exposes JSON API endpoints
for predictions, standings, and team data.

Usage:
    python scripts/run_web.py
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask.json.provider import DefaultJSONProvider


class NumpyJSONProvider(DefaultJSONProvider):
    """Custom JSON provider that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

# Add project root to path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.fetchers import NBADataFetcher
from src.model.predict import Predictor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = Flask(
    __name__,
    static_folder=str(_PROJECT_ROOT / "web" / "static"),
    static_url_path="/static",
)
app.json_provider_class = NumpyJSONProvider
app.json = NumpyJSONProvider(app)

# Lazy-loaded singletons — created on first request
_fetcher: NBADataFetcher | None = None
_predictor_xgb: Predictor | None = None
_predictor_lr: Predictor | None = None


def _get_fetcher() -> NBADataFetcher:
    global _fetcher
    if _fetcher is None:
        _fetcher = NBADataFetcher()
    return _fetcher


def _get_predictor(model_type: str = "xgboost") -> Predictor:
    global _predictor_xgb, _predictor_lr
    if model_type == "logistic_regression":
        if _predictor_lr is None:
            _predictor_lr = Predictor(
                model_type="logistic_regression",
                fetcher=_get_fetcher(),
            )
        return _predictor_lr
    else:
        if _predictor_xgb is None:
            _predictor_xgb = Predictor(
                model_type="xgboost",
                fetcher=_get_fetcher(),
            )
        return _predictor_xgb


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the main dashboard page."""
    return send_from_directory(app.static_folder, "index.html")


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.route("/api/predict")
def api_predict():
    """
    Predict a custom matchup.

    Query params:
        home (str): Home team abbreviation (e.g. BOS)
        away (str): Away team abbreviation (e.g. LAL)
        model (str): "xgboost" or "lr" (default: xgboost)
    """
    home = request.args.get("home", "").upper()
    away = request.args.get("away", "").upper()
    model = request.args.get("model", "xgboost")

    if not home or not away:
        return jsonify({"error": "Missing 'home' and 'away' query params"}), 400

    if home == away:
        return jsonify({"error": "Home and away teams must be different"}), 400

    model_type = "logistic_regression" if model in ("lr", "logistic_regression") else "xgboost"

    try:
        predictor = _get_predictor(model_type)
        result = predictor.predict_game(
            team_a_abbr=home,
            team_b_abbr=away,
            home_team=home,
        )
        return jsonify(_prediction_to_dict(result))
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/api/today")
def api_today():
    """
    Get predictions for all of today's games.

    Query params:
        model (str): "xgboost" or "lr" (default: xgboost)
    """
    model = request.args.get("model", "xgboost")
    model_type = "logistic_regression" if model in ("lr", "logistic_regression") else "xgboost"

    try:
        predictor = _get_predictor(model_type)
        results = predictor.predict_today()
        return jsonify({
            "games": [_prediction_to_dict(r) for r in results],
            "count": len(results),
            "model": model_type,
        })
    except Exception as e:
        logger.error(f"Today's predictions failed: {e}", exc_info=True)
        return jsonify({"error": str(e), "games": [], "count": 0}), 500


@app.route("/api/standings")
def api_standings():
    """Get current season standings for all 30 teams."""
    season = request.args.get("season", "2024-25")

    try:
        fetcher = _get_fetcher()
        standings = fetcher.fetch_team_standings(season)
        teams = []
        for t in standings:
            teams.append({
                "team_id": t.team_id,
                "abbreviation": t.abbreviation.upper(),
                "full_name": t.full_name,
                "conference": t.conference,
                "wins": t.wins,
                "losses": t.losses,
                "win_pct": round(t.win_pct, 3),
                "home_record": f"{t.home_wins}-{t.home_losses}",
                "away_record": f"{t.away_wins}-{t.away_losses}",
                "l10": f"{t.last_10_wins}-{t.last_10_losses}",
                "streak": t.streak,
            })
        return jsonify({"standings": teams, "season": season})
    except Exception as e:
        logger.error(f"Standings failed: {e}", exc_info=True)
        return jsonify({"error": str(e), "standings": []}), 500


@app.route("/api/team/<abbr>")
def api_team(abbr: str):
    """Get detailed team info including roster and injuries."""
    abbr = abbr.upper()
    season = request.args.get("season", "2024-25")

    try:
        fetcher = _get_fetcher()
        team_id = fetcher.get_team_id(abbr)
        if not team_id:
            return jsonify({"error": f"Unknown team: {abbr}"}), 404

        # Get standings for this team
        standings = fetcher.fetch_team_standings(season)
        team_record = next((t for t in standings if t.team_id == team_id), None)

        # Get player stats (top rotation)
        players = fetcher.fetch_player_stats(team_id, season)
        rotation = players[:10]  # top 10 by minutes

        # Get injuries for this team
        injuries = fetcher.fetch_injury_report()
        team_injuries = [i for i in injuries if i.team_abbreviation.upper() == abbr]

        return jsonify({
            "abbreviation": abbr,
            "team_id": team_id,
            "record": {
                "wins": team_record.wins if team_record else 0,
                "losses": team_record.losses if team_record else 0,
                "win_pct": round(team_record.win_pct, 3) if team_record else 0,
                "streak": team_record.streak if team_record else "",
            },
            "roster": [
                {
                    "name": p.full_name,
                    "minutes": round(p.minutes, 1),
                    "points": round(p.points, 1),
                    "rebounds": round(p.rebounds, 1),
                    "assists": round(p.assists, 1),
                    "ts_pct": round(p.ts_pct, 3),
                }
                for p in rotation
            ],
            "injuries": [
                {
                    "player": i.player_name,
                    "status": i.status.value,
                    "reason": i.reason,
                }
                for i in team_injuries
            ],
        })
    except Exception as e:
        logger.error(f"Team info failed for {abbr}: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _prediction_to_dict(result) -> dict:
    """Convert a PredictionResult to a JSON-friendly dict."""
    return {
        "home_team": result.home_team,
        "away_team": result.team_b_abbr if result.home_team == result.team_a_abbr else result.team_a_abbr,
        "home_abbr": result.home_team,
        "away_abbr": result.team_b_abbr if result.home_team == result.team_a_abbr else result.team_a_abbr,
        "home_win_prob": round(
            result.team_a_win_prob if result.home_team == result.team_a_abbr else result.team_b_win_prob,
            3,
        ),
        "away_win_prob": round(
            result.team_b_win_prob if result.home_team == result.team_a_abbr else result.team_a_win_prob,
            3,
        ),
        "predicted_winner": (
            result.team_a_abbr if result.team_a_win_prob > 0.5 else result.team_b_abbr
        ),
        "factors": {k: float(v) for k, v in result.factor_contributions.items()},
        "model": result.model_version,
        "timestamp": result.timestamp,
    }


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    app.run(host="0.0.0.0", port=5000, debug=True)
