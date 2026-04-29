"""
Data models for the NBA Simulator.

Pydantic models representing teams, players, games, injuries, and matchups.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class InjuryStatus(str, Enum):
    """NBA injury report status categories."""
    OUT = "Out"
    DOUBTFUL = "Doubtful"
    QUESTIONABLE = "Questionable"
    PROBABLE = "Probable"
    GTD = "Game Time Decision"
    AVAILABLE = "Available"


class SeasonTarget(str, Enum):
    """Team season strategy tier."""
    TANKING = "tanking"
    REBUILDING = "rebuilding"
    PLAY_IN = "play-in"
    PLAYOFF = "playoff"
    CONTENDER = "contender"


# ---------------------------------------------------------------------------
# Core Models
# ---------------------------------------------------------------------------

@dataclass
class Team:
    """NBA team identity and current-season record."""
    team_id: int
    abbreviation: str  # e.g. "BOS"
    full_name: str     # e.g. "Boston Celtics"
    conference: str    # "East" or "West"
    wins: int = 0
    losses: int = 0
    # Advanced
    home_wins: int = 0
    home_losses: int = 0
    away_wins: int = 0
    away_losses: int = 0
    last_10_wins: int = 0
    last_10_losses: int = 0
    streak: str = ""   # e.g. "W5", "L2"

    @property
    def win_pct(self) -> float:
        total = self.wins + self.losses
        return self.wins / total if total > 0 else 0.0


@dataclass
class TeamStats:
    """Team-level advanced / Four Factors stats for a season."""
    team_id: int
    season: str  # e.g. "2024-25"
    # Ratings (per 100 possessions)
    off_rating: float = 0.0
    def_rating: float = 0.0
    net_rating: float = 0.0
    pace: float = 0.0
    # Four Factors — Offense
    efg_pct: float = 0.0
    tov_pct: float = 0.0
    orb_pct: float = 0.0
    ft_rate: float = 0.0
    # Four Factors — Defense
    opp_efg_pct: float = 0.0
    opp_tov_pct: float = 0.0
    opp_orb_pct: float = 0.0   # actually DRB% complement
    opp_ft_rate: float = 0.0
    # Shooting profile
    three_pt_rate: float = 0.0   # 3PA / FGA
    assist_pct: float = 0.0
    # Points distribution
    pts_in_paint: float = 0.0
    pts_fastbreak: float = 0.0


@dataclass
class Player:
    """Individual player identity and per-game stats."""
    player_id: int
    full_name: str
    team_id: int
    position: str
    # Per-game counting stats
    minutes: float = 0.0
    points: float = 0.0
    rebounds: float = 0.0
    assists: float = 0.0
    steals: float = 0.0
    blocks: float = 0.0
    turnovers: float = 0.0
    # Advanced
    per: float = 0.0          # Player Efficiency Rating
    ts_pct: float = 0.0       # True Shooting %
    usg_pct: float = 0.0      # Usage Rate
    ast_pct: float = 0.0      # Assist %
    # Impact
    vorp: float = 0.0         # Value Over Replacement Player
    win_shares: float = 0.0
    bpm: float = 0.0          # Box Plus/Minus


@dataclass
class PlayerHustleStats:
    """Hustle / tracking stats for a player (per game)."""
    player_id: int
    season: str
    contested_shots: float = 0.0
    deflections: float = 0.0
    loose_balls_recovered: float = 0.0
    charges_drawn: float = 0.0
    screen_assists: float = 0.0


@dataclass
class InjuryEntry:
    """A single entry from the NBA injury report."""
    player_id: int
    player_name: str
    team_id: int
    team_abbreviation: str
    status: InjuryStatus
    reason: str = ""           # e.g. "Right Ankle Sprain"
    # Impact metrics (filled in during feature engineering)
    player_vorp: float = 0.0
    player_win_shares: float = 0.0
    # GTD-specific: expected performance degradation (0.0 = full, 1.0 = out)
    gtd_degradation: float = 0.0


@dataclass
class MatchupRecord:
    """Defensive matchup data: how defender X performed against offensive player Y."""
    defender_id: int
    defender_name: str
    offender_id: int
    offender_name: str
    season: str
    # Matchup stats
    possessions: int = 0
    matchup_minutes: float = 0.0
    player_pts: float = 0.0        # points scored by offender
    player_fg_pct: float = 0.0     # offender FG% when guarded by defender
    player_fg3_pct: float = 0.0
    # Differential
    diff_fg_pct: float = 0.0       # offender FG% vs their season avg


@dataclass
class Game:
    """A scheduled or completed NBA game."""
    game_id: str
    date: str                    # "YYYY-MM-DD"
    home_team_id: int
    away_team_id: int
    home_team_abbr: str = ""
    away_team_abbr: str = ""
    # Result (None if game hasn't happened yet)
    home_score: Optional[int] = None
    away_score: Optional[int] = None

    @property
    def is_completed(self) -> bool:
        return self.home_score is not None and self.away_score is not None

    @property
    def home_win(self) -> Optional[bool]:
        if not self.is_completed:
            return None
        return self.home_score > self.away_score


@dataclass
class TeamHistory:
    """Historical team data for season-target classification."""
    team_id: int
    season: str
    avg_roster_age: float = 0.0
    rookie_contract_pct: float = 0.0   # % of roster on rookie deals
    draft_pick_usage: int = 0          # lottery picks used in last 2 years
    trade_acquisitions: int = 0        # mid-season trade count
    win_pct_first_half: float = 0.0
    win_pct_second_half: float = 0.0
    veteran_buyouts: int = 0
    # Label (filled by user for training data)
    season_target: Optional[SeasonTarget] = None


@dataclass
class PredictionResult:
    """Output of the win-probability model."""
    team_a_id: int
    team_a_abbr: str
    team_b_id: int
    team_b_abbr: str
    home_team: str               # abbreviation of home team
    team_a_win_prob: float = 0.0
    team_b_win_prob: float = 0.0
    # Factor contributions (feature importance breakdown)
    factor_contributions: dict = field(default_factory=dict)
    # Metadata
    model_version: str = ""
    timestamp: str = ""
