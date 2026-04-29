"""
Team-level feature engineering (Factors 1–6).

Transforms raw data from fetchers into numerical features for the model.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.data.models import (
    InjuryEntry,
    InjuryStatus,
    Player,
    SeasonTarget,
    Team,
    TeamStats,
)

logger = logging.getLogger(__name__)


# ======================================================================
# Factor 1: Team Record
# ======================================================================

def compute_record_features(team: Team) -> dict[str, float]:
    """
    Derive features from a team's win-loss record.

    Returns:
        win_pct, home_win_pct, away_win_pct, last10_win_pct,
        streak_value (positive = winning streak, negative = losing)
    """
    home_total = team.home_wins + team.home_losses
    away_total = team.away_wins + team.away_losses
    l10_total = team.last_10_wins + team.last_10_losses

    # Parse streak string like "W5" or "L2"
    streak_val = 0.0
    if team.streak:
        try:
            direction = team.streak[0]
            num = int(team.streak[1:])
            streak_val = num if direction == "W" else -num
        except (IndexError, ValueError):
            streak_val = 0.0

    return {
        "win_pct": team.win_pct,
        "home_win_pct": team.home_wins / home_total if home_total > 0 else 0.5,
        "away_win_pct": team.away_wins / away_total if away_total > 0 else 0.5,
        "last10_win_pct": team.last_10_wins / l10_total if l10_total > 0 else 0.5,
        "streak_value": streak_val,
        "games_played": float(team.wins + team.losses),
    }


# ======================================================================
# Factor 2: Injury Impact
# ======================================================================

# GTD performance degradation multipliers by injury type keyword
_GTD_DEGRADATION = {
    "ankle": 0.20,
    "knee": 0.25,
    "hamstring": 0.25,
    "back": 0.20,
    "shoulder": 0.15,
    "hip": 0.20,
    "quad": 0.20,
    "calf": 0.20,
    "foot": 0.20,
    "wrist": 0.10,
    "finger": 0.05,
    "thumb": 0.05,
    "illness": 0.15,
    "concussion": 0.30,
    "groin": 0.25,
}


def _estimate_gtd_degradation(reason: str) -> float:
    """
    Estimate the performance degradation for a GTD player based on injury type.

    Returns a value between 0 and 1 where:
        0.0 = no degradation (full performance)
        1.0 = complete loss (equivalent to being out)

    For GTD players who play through injuries, this represents expected
    efficiency loss.
    """
    reason_lower = reason.lower()
    for keyword, degradation in _GTD_DEGRADATION.items():
        if keyword in reason_lower:
            return degradation
    return 0.15  # default moderate degradation for unknown injury types


def compute_injury_features(
    injuries: list[InjuryEntry],
    team_id: int,
    roster: list[Player],
) -> dict[str, float]:
    """
    Compute injury impact features for a team.

    Considers:
    - Total win shares / VORP lost to OUT/DOUBTFUL players
    - Degraded contribution from GTD/QUESTIONABLE players

    Returns:
        injury_impact_score: total impact (higher = more damage)
        injured_player_count: raw count of injured players
        injured_minutes_pct: % of total team minutes affected
        gtd_count: number of GTD players
        gtd_degradation_total: total expected performance loss from GTD players
    """
    team_injuries = [i for i in injuries if i.team_id == team_id]

    # Build a lookup: player name → Player object
    roster_by_name = {}
    for p in roster:
        # Normalize names for matching (last, first vs first last)
        roster_by_name[p.full_name.lower()] = p
        parts = p.full_name.split()
        if len(parts) >= 2:
            roster_by_name[f"{parts[-1]}, {parts[0]}".lower()] = p

    total_team_minutes = sum(p.minutes for p in roster) or 1.0

    out_ws = 0.0      # win shares lost (OUT / DOUBTFUL)
    gtd_ws = 0.0      # win shares degraded (GTD / QUESTIONABLE / PROBABLE)
    injured_minutes = 0.0
    gtd_count = 0
    gtd_degradation_total = 0.0
    injured_count = 0

    for inj in team_injuries:
        player = roster_by_name.get(inj.player_name.lower())
        if not player:
            continue

        injured_count += 1
        ws = player.win_shares

        if inj.status in (InjuryStatus.OUT, InjuryStatus.DOUBTFUL):
            # Full loss
            out_ws += ws
            injured_minutes += player.minutes
        elif inj.status in (InjuryStatus.GTD, InjuryStatus.QUESTIONABLE, InjuryStatus.PROBABLE):
            # Partial loss via degradation
            gtd_count += 1
            degradation = _estimate_gtd_degradation(inj.reason)
            gtd_degradation_total += degradation
            gtd_ws += ws * degradation
            injured_minutes += player.minutes * degradation

    return {
        "injury_impact_score": out_ws + gtd_ws,
        "injured_player_count": float(injured_count),
        "injured_minutes_pct": injured_minutes / total_team_minutes,
        "gtd_count": float(gtd_count),
        "gtd_degradation_total": gtd_degradation_total,
    }


# ======================================================================
# Factor 3: Season Target (handled by season_target_classifier.py)
# ======================================================================

def encode_season_target(target: SeasonTarget) -> dict[str, float]:
    """
    One-hot encode the season target tier.

    Also includes a numeric 'ambition_score' (0 = tanking, 4 = contender).
    """
    tiers = list(SeasonTarget)
    ambition = tiers.index(target) if target in tiers else 2

    encoding = {f"target_{t.value}": 0.0 for t in SeasonTarget}
    encoding[f"target_{target.value}"] = 1.0
    encoding["ambition_score"] = float(ambition)
    return encoding


# ======================================================================
# Factor 4: Offense + Defense Score (Four Factors + Ratings)
# ======================================================================

def compute_offense_defense_features(stats: TeamStats) -> dict[str, float]:
    """
    Extract offensive and defensive features from team advanced stats.
    """
    return {
        "off_rating": stats.off_rating,
        "def_rating": stats.def_rating,
        "net_rating": stats.net_rating,
        "pace": stats.pace,
        # Offensive Four Factors
        "efg_pct": stats.efg_pct,
        "tov_pct": stats.tov_pct,
        "orb_pct": stats.orb_pct,
        "ft_rate": stats.ft_rate,
        # Defensive Four Factors
        "opp_efg_pct": stats.opp_efg_pct,
        "opp_tov_pct": stats.opp_tov_pct,
        "opp_orb_pct": stats.opp_orb_pct,
        "opp_ft_rate": stats.opp_ft_rate,
    }


# ======================================================================
# Factor 5: Home Court Advantage
# ======================================================================

def compute_home_court_features(
    team: Team, is_home: bool
) -> dict[str, float]:
    """
    Home court advantage features.

    Returns:
        is_home: 1.0 if playing at home, 0.0 if away
        home_win_pct: team's historical home win% (proxy for home advantage)
    """
    home_total = team.home_wins + team.home_losses
    return {
        "is_home": 1.0 if is_home else 0.0,
        "team_home_win_pct": team.home_wins / home_total if home_total > 0 else 0.5,
    }


# ======================================================================
# Factor 6: Playstyle Clustering
# ======================================================================

class PlaystyleClassifier:
    """
    Clusters teams into playstyle archetypes using K-Means on
    pace, 3-point rate, offensive/defensive ratings, and assist%.

    Archetypes (k=5 default):
        - High-pace offensive
        - 3-point heavy / analytical
        - Balanced
        - Defensive / grinding
        - Inside-heavy / traditional
    """

    def __init__(self, n_clusters: int = 5):
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self._feature_cols = ["pace", "three_pt_rate", "off_rating", "def_rating", "assist_pct"]
        self._is_fitted = False

    def fit(self, all_team_stats: list[TeamStats]) -> None:
        """Fit the clusterer on all 30 teams' stats."""
        data = []
        for ts in all_team_stats:
            data.append({
                "pace": ts.pace,
                "three_pt_rate": ts.three_pt_rate,
                "off_rating": ts.off_rating,
                "def_rating": ts.def_rating,
                "assist_pct": ts.assist_pct,
            })
        df = pd.DataFrame(data)
        X = self.scaler.fit_transform(df[self._feature_cols])
        self.kmeans.fit(X)
        self._is_fitted = True

    def predict_cluster(self, stats: TeamStats) -> int:
        """Return the cluster ID for a team."""
        if not self._is_fitted:
            raise RuntimeError("PlaystyleClassifier must be fit before predicting.")
        row = pd.DataFrame([{
            "pace": stats.pace,
            "three_pt_rate": stats.three_pt_rate,
            "off_rating": stats.off_rating,
            "def_rating": stats.def_rating,
            "assist_pct": stats.assist_pct,
        }])
        X = self.scaler.transform(row[self._feature_cols])
        return int(self.kmeans.predict(X)[0])

    def get_playstyle_features(self, stats: TeamStats) -> dict[str, float]:
        """
        Return playstyle features: raw metrics + cluster one-hot encoding.
        """
        features = {
            "playstyle_pace": stats.pace,
            "playstyle_3pt_rate": stats.three_pt_rate,
            "playstyle_off_rating": stats.off_rating,
            "playstyle_def_rating": stats.def_rating,
            "playstyle_assist_pct": stats.assist_pct,
        }

        if self._is_fitted:
            cluster = self.predict_cluster(stats)
            for i in range(self.n_clusters):
                features[f"playstyle_cluster_{i}"] = 1.0 if i == cluster else 0.0
        else:
            # If not fitted, just use raw features
            for i in range(self.n_clusters):
                features[f"playstyle_cluster_{i}"] = 0.0

        return features
