"""
Feature vector builder.

Assembles all 7 factors into a single feature vector for a matchup
between Team A and Team B.

The key design decision: most features are expressed as DIFFERENTIALS
(team_a_value - team_b_value) so the model learns relative strength.
Some features (like home court) are absolute.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from src.data.fetchers import NBADataFetcher
from src.data.models import (
    InjuryEntry,
    MatchupRecord,
    Player,
    PlayerHustleStats,
    SeasonTarget,
    Team,
    TeamStats,
)
from src.features.player_features import (
    compute_matchup_features,
    compute_rotation_features,
    get_rotation_players,
)
from src.features.season_target_classifier import SeasonTargetClassifier
from src.features.team_features import (
    PlaystyleClassifier,
    compute_home_court_features,
    compute_injury_features,
    compute_offense_defense_features,
    compute_record_features,
    encode_season_target,
)

logger = logging.getLogger(__name__)


class FeatureBuilder:
    """
    Builds a complete feature vector for a Team A vs Team B matchup.

    Usage:
        builder = FeatureBuilder()
        features = builder.build(team_a_abbr="BOS", team_b_abbr="LAL", home_team="BOS")
        # features is a dict[str, float] suitable for model input
    """

    def __init__(
        self,
        fetcher: Optional[NBADataFetcher] = None,
        season: str = "2024-25",
    ):
        self.fetcher = fetcher or NBADataFetcher()
        self.season = season
        self.playstyle_clf = PlaystyleClassifier()
        self.season_target_clf = SeasonTargetClassifier()
        self._playstyle_fitted = False

    def build(
        self,
        team_a_abbr: str,
        team_b_abbr: str,
        home_team: str,
        season: Optional[str] = None,
    ) -> dict[str, float]:
        """
        Build the full feature vector for a matchup.

        Parameters
        ----------
        team_a_abbr : str
            Abbreviation for team A (e.g. "BOS").
        team_b_abbr : str
            Abbreviation for team B (e.g. "LAL").
        home_team : str
            Abbreviation of whichever team is at home.
        season : str, optional
            Override the season.

        Returns
        -------
        dict[str, float]
            Complete feature vector with differential features.
        """
        season = season or self.season
        features: dict[str, float] = {}

        # Resolve team IDs
        team_a_id = self.fetcher.get_team_id(team_a_abbr)
        team_b_id = self.fetcher.get_team_id(team_b_abbr)
        if not team_a_id or not team_b_id:
            raise ValueError(f"Could not find team IDs for {team_a_abbr} / {team_b_abbr}")

        # ============================================================
        # Fetch all data
        # ============================================================
        logger.info(f"Fetching data for {team_a_abbr} vs {team_b_abbr}...")

        standings = self.fetcher.fetch_team_standings(season)
        team_stats = self.fetcher.fetch_team_stats(season)
        injuries = self.fetcher.fetch_injury_report()
        hustle_stats = self.fetcher.fetch_hustle_stats(season)

        # Try to get matchup stats (may fail gracefully)
        matchup_records = self.fetcher.fetch_matchup_stats(season)

        # Player stats for both teams
        players_a = self.fetcher.fetch_player_stats(team_a_id, season)
        players_b = self.fetcher.fetch_player_stats(team_b_id, season)

        # Look up team objects
        team_a = self._find_team(standings, team_a_id)
        team_b = self._find_team(standings, team_b_id)
        stats_a = self._find_stats(team_stats, team_a_id)
        stats_b = self._find_stats(team_stats, team_b_id)

        if not all([team_a, team_b, stats_a, stats_b]):
            raise RuntimeError(
                f"Missing data for matchup. "
                f"team_a={team_a is not None}, team_b={team_b is not None}, "
                f"stats_a={stats_a is not None}, stats_b={stats_b is not None}"
            )

        is_a_home = home_team.upper() == team_a_abbr.upper()

        # ============================================================
        # Factor 1: Team Record (differential)
        # ============================================================
        rec_a = compute_record_features(team_a)
        rec_b = compute_record_features(team_b)
        for key in rec_a:
            features[f"record_diff_{key}"] = rec_a[key] - rec_b[key]

        # ============================================================
        # Factor 2: Injury Impact (differential)
        # ============================================================
        inj_a = compute_injury_features(injuries, team_a_id, players_a)
        inj_b = compute_injury_features(injuries, team_b_id, players_b)
        for key in inj_a:
            features[f"injury_diff_{key}"] = inj_a[key] - inj_b[key]

        # ============================================================
        # Factor 3: Season Target
        # ============================================================
        hist_a = self.fetcher.fetch_team_history(team_a_id, season)
        hist_b = self.fetcher.fetch_team_history(team_b_id, season)
        target_a = self.season_target_clf.predict(hist_a)
        target_b = self.season_target_clf.predict(hist_b)
        enc_a = encode_season_target(target_a)
        enc_b = encode_season_target(target_b)
        # Ambition differential
        features["target_ambition_diff"] = enc_a["ambition_score"] - enc_b["ambition_score"]
        # Individual targets (one-hot for both teams)
        for key in enc_a:
            features[f"team_a_{key}"] = enc_a[key]
            features[f"team_b_{key}"] = enc_b[key]

        # ============================================================
        # Factor 4: Offense + Defense (differential)
        # ============================================================
        od_a = compute_offense_defense_features(stats_a)
        od_b = compute_offense_defense_features(stats_b)
        for key in od_a:
            features[f"od_diff_{key}"] = od_a[key] - od_b[key]

        # ============================================================
        # Factor 5: Home Court Advantage
        # ============================================================
        hc_a = compute_home_court_features(team_a, is_a_home)
        hc_b = compute_home_court_features(team_b, not is_a_home)
        features["is_team_a_home"] = hc_a["is_home"]
        features["home_court_win_pct_diff"] = (
            hc_a["team_home_win_pct"] - hc_b["team_home_win_pct"]
        )

        # ============================================================
        # Factor 6: Playstyle (raw + cluster)
        # ============================================================
        if not self._playstyle_fitted:
            self.playstyle_clf.fit(team_stats)
            self._playstyle_fitted = True

        ps_a = self.playstyle_clf.get_playstyle_features(stats_a)
        ps_b = self.playstyle_clf.get_playstyle_features(stats_b)
        for key in ps_a:
            if key.startswith("playstyle_cluster_"):
                # One-hot: keep both teams' clusters
                features[f"team_a_{key}"] = ps_a[key]
                features[f"team_b_{key}"] = ps_b[key]
            else:
                features[f"ps_diff_{key}"] = ps_a[key] - ps_b[key]

        # ============================================================
        # Factor 7: Player Stats (differential)
        # ============================================================
        rotation_a = get_rotation_players(players_a)
        rotation_b = get_rotation_players(players_b)

        rot_feat_a = compute_rotation_features(rotation_a, hustle_stats)
        rot_feat_b = compute_rotation_features(rotation_b, hustle_stats)
        for key in rot_feat_a:
            features[f"player_diff_{key}"] = rot_feat_a[key] - rot_feat_b[key]

        # Factor 7b: Defensive matchups
        matchup_feats = compute_matchup_features(
            rotation_a, rotation_b, matchup_records
        )
        features.update(matchup_feats)

        logger.info(f"Built feature vector with {len(features)} features")
        return features

    # ------------------------------------------------------------------
    # Build for historical game (used during training)
    # ------------------------------------------------------------------

    def build_for_game(
        self,
        home_team_id: int,
        away_team_id: int,
        season: str,
    ) -> Optional[dict[str, float]]:
        """
        Build features for a historical game.

        Used during model training.  Looks up abbreviations from team IDs.
        Returns None if data is unavailable.
        """
        all_teams = self.fetcher.get_all_teams()
        id_to_abbr = {t["id"]: t["abbreviation"] for t in all_teams}

        home_abbr = id_to_abbr.get(home_team_id)
        away_abbr = id_to_abbr.get(away_team_id)

        if not home_abbr or not away_abbr:
            return None

        try:
            return self.build(
                team_a_abbr=home_abbr,
                team_b_abbr=away_abbr,
                home_team=home_abbr,
                season=season,
            )
        except Exception as e:
            logger.warning(f"Failed to build features for {home_abbr} vs {away_abbr}: {e}")
            return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_team(standings: list[Team], team_id: int) -> Optional[Team]:
        for t in standings:
            if t.team_id == team_id:
                return t
        return None

    @staticmethod
    def _find_stats(all_stats: list[TeamStats], team_id: int) -> Optional[TeamStats]:
        for s in all_stats:
            if s.team_id == team_id:
                return s
        return None


def get_feature_names() -> list[str]:
    """
    Return a representative list of all feature names.

    Useful for model inspection and SHAP analysis.
    This is approximate — the exact set depends on the runtime data.
    """
    # We'd need to run a dummy build to get the exact list.
    # For now, return the categories.
    return [
        # Factor 1: Record
        "record_diff_win_pct", "record_diff_home_win_pct",
        "record_diff_away_win_pct", "record_diff_last10_win_pct",
        "record_diff_streak_value", "record_diff_games_played",
        # Factor 2: Injuries
        "injury_diff_injury_impact_score", "injury_diff_injured_player_count",
        "injury_diff_injured_minutes_pct", "injury_diff_gtd_count",
        "injury_diff_gtd_degradation_total",
        # Factor 3: Season Target
        "target_ambition_diff",
        # Factor 4: Off/Def
        "od_diff_off_rating", "od_diff_def_rating", "od_diff_net_rating",
        "od_diff_pace", "od_diff_efg_pct", "od_diff_tov_pct",
        # Factor 5: Home court
        "is_team_a_home", "home_court_win_pct_diff",
        # Factor 6: Playstyle
        "ps_diff_playstyle_pace", "ps_diff_playstyle_3pt_rate",
        # Factor 7: Players
        "player_diff_rotation_size", "player_diff_avg_per",
        "player_diff_weighted_ts_pct", "player_diff_total_win_shares",
        "player_diff_star_concentration",
        # Factor 7b: Matchups
        "matchup_def_advantage_a", "matchup_def_advantage_b",
        "matchup_possessions",
    ]
