"""
Player-level feature engineering (Factor 7).

Handles:
- Dynamic rotation detection (varying rotation sizes per team)
- Per-player stats aggregation for the rotation
- Defensive matchup quality features
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from src.data.models import (
    MatchupRecord,
    Player,
    PlayerHustleStats,
)

logger = logging.getLogger(__name__)

# ======================================================================
# Rotation Detection
# ======================================================================

def detect_rotation_size(players: list[Player], min_minutes: float = 12.0) -> int:
    """
    Dynamically detect the rotation size for a team based on minutes distribution.

    Logic:
    - A rotation player is one who averages >= `min_minutes` per game.
    - Some teams run 7-8 man rotations, others 10+.
    - We also look for natural "gaps" in minutes distribution.

    Returns the number of rotation players (minimum 5, maximum 13).
    """
    if not players:
        return 8  # fallback

    # Players should already be sorted by minutes descending
    sorted_players = sorted(players, key=lambda p: p.minutes, reverse=True)

    # Method 1: Count players above the minutes threshold
    above_threshold = [p for p in sorted_players if p.minutes >= min_minutes]
    count_above = len(above_threshold)

    # Method 2: Find the biggest gap in minutes distribution
    # This catches teams with clear minute drop-offs
    if len(sorted_players) >= 5:
        minutes_list = [p.minutes for p in sorted_players[:13]]  # cap at 13
        gaps = []
        for i in range(1, len(minutes_list)):
            gap = minutes_list[i - 1] - minutes_list[i]
            gaps.append((i, gap))

        # Find the biggest gap after the 5th player (minimum rotation)
        significant_gaps = [(idx, gap) for idx, gap in gaps if idx >= 5 and gap > 5.0]
        if significant_gaps:
            # Cut at the biggest gap
            biggest_gap_idx = max(significant_gaps, key=lambda x: x[1])[0]
            count_gap = biggest_gap_idx
        else:
            count_gap = count_above
    else:
        count_gap = count_above

    # Take the method that gives a reasonable rotation
    rotation_size = max(count_above, count_gap)    
    return max(5, min(13, rotation_size))


def get_rotation_players(players: list[Player]) -> list[Player]:
    """
    Return the rotation players for a team, dynamically sized.
    """
    sorted_players = sorted(players, key=lambda p: p.minutes, reverse=True)
    n = detect_rotation_size(sorted_players)
    return sorted_players[:n]


# ======================================================================
# Player Stats Aggregation
# ======================================================================

def compute_rotation_features(
    rotation: list[Player],
    hustle_stats: Optional[list[PlayerHustleStats]] = None,
) -> dict[str, float]:
    """
    Aggregate stats across the rotation into team-level features.

    Returns features keyed as:
        - rotation_size
        - avg_*/median_*/max_* for key advanced stats
        - hustle_* aggregates
        - star_concentration: how concentrated the scoring is in top 2 players
    """
    if not rotation:
        return _empty_rotation_features()

    n = len(rotation)

    # Build hustle lookup
    hustle_by_id: dict[int, PlayerHustleStats] = {}
    if hustle_stats:
        for h in hustle_stats:
            hustle_by_id[h.player_id] = h

    # Collect arrays
    minutes = np.array([p.minutes for p in rotation])
    points = np.array([p.points for p in rotation])
    per_vals = np.array([p.per for p in rotation])
    ts_pcts = np.array([p.ts_pct for p in rotation])
    usg_pcts = np.array([p.usg_pct for p in rotation])
    ast_pcts = np.array([p.ast_pct for p in rotation])
    bpm_vals = np.array([p.bpm for p in rotation])

    # Hustle arrays
    contested = np.array([
        hustle_by_id.get(p.player_id, PlayerHustleStats(player_id=0, season="")).contested_shots
        for p in rotation
    ])
    deflections = np.array([
        hustle_by_id.get(p.player_id, PlayerHustleStats(player_id=0, season="")).deflections
        for p in rotation
    ])

    # Star concentration: what % of rotation points come from top 2 players
    total_pts = points.sum() or 1.0
    top2_pts = np.sort(points)[-2:].sum() if n >= 2 else points.sum()
    star_concentration = top2_pts / total_pts

    # Minutes-weighted averages for key stats
    total_min = minutes.sum() or 1.0
    weights = minutes / total_min

    features = {
        "rotation_size": float(n),
        # Scoring & efficiency
        "avg_points": float(points.mean()),
        "avg_per": float(per_vals.mean()),
        "avg_ts_pct": float(ts_pcts.mean()),
        "weighted_ts_pct": float(np.average(ts_pcts, weights=weights)),
        "max_per": float(per_vals.max()),
        "avg_usg_pct": float(usg_pcts.mean()),
        "avg_ast_pct": float(ast_pcts.mean()),
        # Impact
        "avg_bpm": float(bpm_vals.mean()),
        "max_bpm": float(bpm_vals.max()),
        "total_win_shares": float(sum(p.win_shares for p in rotation)),
        # Depth
        "star_concentration": star_concentration,
        "minutes_std": float(minutes.std()),
        # Hustle
        "avg_contested_shots": float(contested.mean()),
        "total_contested_shots": float(contested.sum()),
        "avg_deflections": float(deflections.mean()),
        "total_deflections": float(deflections.sum()),
    }

    return features


def _empty_rotation_features() -> dict[str, float]:
    """Return zero-filled rotation features as a fallback."""
    return {
        "rotation_size": 0.0,
        "avg_points": 0.0,
        "avg_per": 0.0,
        "avg_ts_pct": 0.0,
        "weighted_ts_pct": 0.0,
        "max_per": 0.0,
        "avg_usg_pct": 0.0,
        "avg_ast_pct": 0.0,
        "avg_bpm": 0.0,
        "max_bpm": 0.0,
        "total_win_shares": 0.0,
        "star_concentration": 0.0,
        "minutes_std": 0.0,
        "avg_contested_shots": 0.0,
        "total_contested_shots": 0.0,
        "avg_deflections": 0.0,
        "total_deflections": 0.0,
    }


# ======================================================================
# Defensive Matchup Features
# ======================================================================

def compute_matchup_features(
    team_a_rotation: list[Player],
    team_b_rotation: list[Player],
    matchup_records: list[MatchupRecord],
) -> dict[str, float]:
    """
    Compute how well Team A's defenders historically defend Team B's
    offensive players (and vice versa).

    Returns:
        matchup_def_advantage_a: avg FG% differential when A defends B
            (negative = A defends B well)
        matchup_def_advantage_b: avg FG% differential when B defends A
        matchup_possessions: total matchup possessions found
    """
    team_a_ids = {p.player_id for p in team_a_rotation}
    team_b_ids = {p.player_id for p in team_b_rotation}

    # A defending B: defender from A, offender from B
    a_def_b_diffs = []
    b_def_a_diffs = []
    total_poss = 0

    for m in matchup_records:
        if m.possessions < 10:
            # Skip insignificant matchups
            continue

        if m.defender_id in team_a_ids and m.offender_id in team_b_ids:
            a_def_b_diffs.append(m.diff_fg_pct)
            total_poss += m.possessions

        elif m.defender_id in team_b_ids and m.offender_id in team_a_ids:
            b_def_a_diffs.append(m.diff_fg_pct)
            total_poss += m.possessions

    return {
        "matchup_def_advantage_a": float(np.mean(a_def_b_diffs)) if a_def_b_diffs else 0.0,
        "matchup_def_advantage_b": float(np.mean(b_def_a_diffs)) if b_def_a_diffs else 0.0,
        "matchup_possessions": float(total_poss),
    }
