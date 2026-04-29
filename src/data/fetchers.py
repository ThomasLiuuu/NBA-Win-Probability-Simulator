"""
Data fetchers for the NBA Simulator.

Wraps the nba_api library (and other sources) to pull team standings,
advanced stats, player stats, injury reports, hustle stats, matchup data,
and schedule information.  All fetchers use the DataCache to avoid redundant
API calls.

Usage:
    fetcher = NBADataFetcher()
    standings = fetcher.fetch_team_standings("2024-25")
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime
from typing import Optional

import pandas as pd

from src.data.cache import DataCache
from src.data.models import (
    Game,
    InjuryEntry,
    InjuryStatus,
    MatchupRecord,
    Player,
    PlayerHustleStats,
    Team,
    TeamHistory,
    TeamStats,
)

logger = logging.getLogger(__name__)

# Throttle between NBA API calls to avoid rate-limiting
_API_DELAY_SECONDS = 0.6


def _sleep() -> None:
    """Polite delay between API requests."""
    time.sleep(_API_DELAY_SECONDS)


class NBADataFetcher:
    """
    Central data fetcher.  All methods return domain model objects (or lists
    thereof) and transparently use the SQLite cache.
    """

    def __init__(self, cache: Optional[DataCache] = None):
        self.cache = cache or DataCache()

    # ==================================================================
    # 1. Team Standings / Record
    # ==================================================================

    def fetch_team_standings(self, season: str = "2024-25") -> list[Team]:
        """
        Fetch current-season standings for all 30 teams.

        Returns a list of Team objects with W-L, home/away splits, L10, streak.
        """
        cache_key = f"standings_{season}"
        cached = self.cache.get("standings", cache_key)
        if cached:
            return [Team(**t) for t in cached]

        from nba_api.stats.endpoints import leaguestandingsv3

        _sleep()
        standings = leaguestandingsv3.LeagueStandingsV3(
            season=season,
            league_id="00",
        )
        df = standings.get_data_frames()[0]

        teams: list[Team] = []
        for _, row in df.iterrows():
            team = Team(
                team_id=int(row["TeamID"]),
                abbreviation=row.get("TeamSlug", row.get("TeamAbbreviation", "")),
                full_name=row.get("TeamName", ""),
                conference=row.get("Conference", ""),
                wins=int(row.get("WINS", 0)),
                losses=int(row.get("LOSSES", 0)),
                home_wins=int(row.get("HomeRecord", "0-0").split("-")[0]) if isinstance(row.get("HomeRecord"), str) else 0,
                home_losses=int(row.get("HomeRecord", "0-0").split("-")[1]) if isinstance(row.get("HomeRecord"), str) else 0,
                away_wins=int(row.get("RoadRecord", "0-0").split("-")[0]) if isinstance(row.get("RoadRecord"), str) else 0,
                away_losses=int(row.get("RoadRecord", "0-0").split("-")[1]) if isinstance(row.get("RoadRecord"), str) else 0,
                last_10_wins=int(row.get("L10Record", "0-0").split("-")[0]) if isinstance(row.get("L10Record"), str) else 0,
                last_10_losses=int(row.get("L10Record", "0-0").split("-")[1]) if isinstance(row.get("L10Record"), str) else 0,
                streak=str(row.get("CurrentStreak", "")),
            )
            teams.append(team)

        # Cache as list of dicts
        from dataclasses import asdict
        self.cache.put("standings", cache_key, [asdict(t) for t in teams])
        return teams

    # ==================================================================
    # 2. Team Advanced Stats
    # ==================================================================

    def fetch_team_stats(self, season: str = "2024-25") -> list[TeamStats]:
        """
        Fetch team-level advanced stats (ratings, Four Factors, pace, etc.).

        Returns one TeamStats per team (30 total).
        """
        cache_key = f"team_stats_{season}"
        cached = self.cache.get("team_stats", cache_key)
        if cached:
            return [TeamStats(**t) for t in cached]

        from nba_api.stats.endpoints import leaguedashteamstats

        _sleep()
        resp = leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="Per100Possessions",
        )
        df = resp.get_data_frames()[0]

        stats_list: list[TeamStats] = []
        for _, row in df.iterrows():
            ts = TeamStats(
                team_id=int(row["TEAM_ID"]),
                season=season,
                off_rating=float(row.get("OFF_RATING", 0)),
                def_rating=float(row.get("DEF_RATING", 0)),
                net_rating=float(row.get("NET_RATING", 0)),
                pace=float(row.get("PACE", 0)),
                efg_pct=float(row.get("EFG_PCT", 0)),
                tov_pct=float(row.get("TM_TOV_PCT", 0)),
                orb_pct=float(row.get("OREB_PCT", 0)),
                ft_rate=float(row.get("FTA_RATE", 0)),
                opp_efg_pct=float(row.get("OPP_EFG_PCT", 0)),
                opp_tov_pct=float(row.get("OPP_TOV_PCT", 0)),
                opp_orb_pct=float(row.get("OPP_OREB_PCT", 0)),
                opp_ft_rate=float(row.get("OPP_FTA_RATE", 0)),
            )
            stats_list.append(ts)

        # Also fetch shooting profile (basic stats) for 3PT rate, AST%, etc.
        _sleep()
        resp_base = leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            measure_type_detailed_defense="Base",
        )
        df_base = resp_base.get_data_frames()[0]

        for ts in stats_list:
            row = df_base[df_base["TEAM_ID"] == ts.team_id]
            if len(row) > 0:
                row = row.iloc[0]
                fga = float(row.get("FGA", 1))
                fg3a = float(row.get("FG3A", 0))
                ts.three_pt_rate = fg3a / fga if fga > 0 else 0.0
                ts.assist_pct = float(row.get("AST", 0))  # raw AST per game

        from dataclasses import asdict
        self.cache.put("team_stats", cache_key, [asdict(t) for t in stats_list])
        return stats_list

    # ==================================================================
    # 3. Player Stats
    # ==================================================================

    def fetch_player_stats(
        self, team_id: int, season: str = "2024-25"
    ) -> list[Player]:
        """
        Fetch per-game + advanced stats for all players on a team.

        Sorted by minutes descending so you can easily take the rotation.
        """
        cache_key = f"player_stats_{team_id}_{season}"
        cached = self.cache.get("player_stats", cache_key)
        if cached:
            return [Player(**p) for p in cached]

        from nba_api.stats.endpoints import leaguedashplayerstats

        # Per-game base stats
        _sleep()
        resp = leaguedashplayerstats.LeagueDashPlayerStats(
            season=season,
            per_mode_detailed="PerGame",
            team_id_nullable=team_id,
        )
        df = resp.get_data_frames()[0]

        # Advanced stats
        _sleep()
        resp_adv = leaguedashplayerstats.LeagueDashPlayerStats(
            season=season,
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
            team_id_nullable=team_id,
        )
        df_adv = resp_adv.get_data_frames()[0]

        players: list[Player] = []
        for _, row in df.iterrows():
            pid = int(row["PLAYER_ID"])
            adv_row = df_adv[df_adv["PLAYER_ID"] == pid]

            p = Player(
                player_id=pid,
                full_name=row.get("PLAYER_NAME", ""),
                team_id=team_id,
                position="",   # can be enriched later
                minutes=float(row.get("MIN", 0)),
                points=float(row.get("PTS", 0)),
                rebounds=float(row.get("REB", 0)),
                assists=float(row.get("AST", 0)),
                steals=float(row.get("STL", 0)),
                blocks=float(row.get("BLK", 0)),
                turnovers=float(row.get("TOV", 0)),
                per=float(adv_row.iloc[0].get("PIE", 0)) if len(adv_row) > 0 else 0.0,
                ts_pct=float(adv_row.iloc[0].get("TS_PCT", 0)) if len(adv_row) > 0 else 0.0,
                usg_pct=float(adv_row.iloc[0].get("USG_PCT", 0)) if len(adv_row) > 0 else 0.0,
                ast_pct=float(adv_row.iloc[0].get("AST_PCT", 0)) if len(adv_row) > 0 else 0.0,
            )
            players.append(p)

        # Sort by minutes descending
        players.sort(key=lambda p: p.minutes, reverse=True)

        from dataclasses import asdict
        self.cache.put("player_stats", cache_key, [asdict(p) for p in players])
        return players

    # ==================================================================
    # 4. Injury Report
    # ==================================================================

    def fetch_injury_report(self) -> list[InjuryEntry]:
        """
        Fetch the current NBA injury report.

        Tries multiple approaches:
        1. `nbainjuries` package (requires Java)
        2. Web scraping fallback (CBS Sports injury page)
        3. Empty list as last resort
        """
        cached = self.cache.get("injury_report", "current")
        if cached:
            return [InjuryEntry(**e) for e in cached]

        injuries: list[InjuryEntry] = []

        # Approach 1: try nbainjuries package
        try:
            import nbainjuries
            from nba_api.stats.static import teams as nba_teams

            report = nbainjuries.report()
            all_teams = nba_teams.get_teams()
            abbrev_to_id = {t["abbreviation"]: t["id"] for t in all_teams}

            for entry in report:
                status_str = entry.get("Status", "").strip()
                status = self._parse_injury_status(status_str)
                team_abbr = entry.get("Team", "")
                injuries.append(
                    InjuryEntry(
                        player_id=0,
                        player_name=entry.get("Player", ""),
                        team_id=abbrev_to_id.get(team_abbr, 0),
                        team_abbreviation=team_abbr,
                        status=status,
                        reason=entry.get("Description", ""),
                    )
                )
            logger.info(f"Loaded {len(injuries)} injuries via nbainjuries package")

        except Exception as e1:
            logger.info(f"nbainjuries unavailable ({e1}), trying web scraping fallback...")

            # Approach 2: scrape CBS Sports injury page
            try:
                import requests
                from bs4 import BeautifulSoup
                from nba_api.stats.static import teams as nba_teams

                url = "https://www.cbssports.com/nba/injuries/"
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                }
                resp = requests.get(url, headers=headers, timeout=10)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")

                all_teams = nba_teams.get_teams()
                # Build multiple lookup formats for team name matching
                name_to_id = {}
                name_to_abbr = {}
                for t in all_teams:
                    for name_variant in [
                        t["full_name"].lower(),
                        t["nickname"].lower(),
                        t["abbreviation"].lower(),
                        t["city"].lower(),
                    ]:
                        name_to_id[name_variant] = t["id"]
                        name_to_abbr[name_variant] = t["abbreviation"]

                # Parse injury tables from the page
                tables = soup.find_all("table")
                current_team_id = 0
                current_team_abbr = ""

                for table in tables:
                    # Try to find team name from the table's surrounding elements
                    header = table.find_previous(["h2", "h3", "h4", "span"])
                    if header:
                        team_text = header.get_text(strip=True).lower()
                        for name, tid in name_to_id.items():
                            if name in team_text:
                                current_team_id = tid
                                current_team_abbr = name_to_abbr.get(name, "")
                                break

                    rows = table.find_all("tr")
                    for row in rows[1:]:  # skip header row
                        cols = row.find_all("td")
                        if len(cols) >= 3:
                            player_name = cols[0].get_text(strip=True)
                            status_str = cols[1].get_text(strip=True) if len(cols) > 1 else ""
                            reason = cols[2].get_text(strip=True) if len(cols) > 2 else ""

                            status = self._parse_injury_status(status_str)
                            injuries.append(
                                InjuryEntry(
                                    player_id=0,
                                    player_name=player_name,
                                    team_id=current_team_id,
                                    team_abbreviation=current_team_abbr,
                                    status=status,
                                    reason=reason,
                                )
                            )

                logger.info(f"Loaded {len(injuries)} injuries via web scraping")

            except Exception as e2:
                logger.warning(
                    f"All injury report methods failed. "
                    f"nbainjuries: {e1}, web scrape: {e2}. "
                    f"Injuries will be empty."
                )

        from dataclasses import asdict
        self.cache.put(
            "injury_report", "current",
            [asdict(i) for i in injuries],
        )
        return injuries

    @staticmethod
    def _parse_injury_status(status_str: str) -> InjuryStatus:
        """Parse a status string into an InjuryStatus enum."""
        s = status_str.lower().strip()
        if "out" in s:
            return InjuryStatus.OUT
        elif "doubtful" in s:
            return InjuryStatus.DOUBTFUL
        elif "questionable" in s:
            return InjuryStatus.QUESTIONABLE
        elif "probable" in s:
            return InjuryStatus.PROBABLE
        elif "gtd" in s or "game time" in s or "day-to-day" in s:
            return InjuryStatus.GTD
        return InjuryStatus.OUT  # default to OUT for unknown statuses

    # ==================================================================
    # 5. Hustle Stats
    # ==================================================================

    def fetch_hustle_stats(self, season: str = "2024-25") -> list[PlayerHustleStats]:
        """
        Fetch league-wide hustle stats (deflections, contested shots, etc.).
        """
        cache_key = f"hustle_{season}"
        cached = self.cache.get("hustle_stats", cache_key)
        if cached:
            return [PlayerHustleStats(**h) for h in cached]

        from nba_api.stats.endpoints import leaguehustlestatsplayer

        _sleep()
        resp = leaguehustlestatsplayer.LeagueHustleStatsPlayer(season=season)
        df = resp.get_data_frames()[0]

        hustle_list: list[PlayerHustleStats] = []
        for _, row in df.iterrows():
            h = PlayerHustleStats(
                player_id=int(row["PLAYER_ID"]),
                season=season,
                contested_shots=float(row.get("CONTESTED_SHOTS", 0)),
                deflections=float(row.get("DEFLECTIONS", 0)),
                loose_balls_recovered=float(row.get("LOOSE_BALLS_RECOVERED", 0)),
                charges_drawn=float(row.get("CHARGES_DRAWN", 0)),
                screen_assists=float(row.get("SCREEN_ASSISTS", 0)),
            )
            hustle_list.append(h)

        from dataclasses import asdict
        self.cache.put("hustle_stats", cache_key, [asdict(h) for h in hustle_list])
        return hustle_list

    # ==================================================================
    # 6. Defensive Matchup Stats
    # ==================================================================

    def fetch_matchup_stats(self, season: str = "2024-25") -> list[MatchupRecord]:
        """
        Fetch league-wide defensive matchup data.

        NOTE: This endpoint can be slow / return large datasets.
        We fetch a summary and filter in the feature layer.
        """
        cache_key = f"matchups_{season}"
        cached = self.cache.get("matchup_stats", cache_key)
        if cached:
            return [MatchupRecord(**m) for m in cached]

        try:
            from nba_api.stats.endpoints import leagueseasonmatchups

            _sleep()
            resp = leagueseasonmatchups.LeagueSeasonMatchups(season=season)
            df = resp.get_data_frames()[0]

            matchups: list[MatchupRecord] = []
            for _, row in df.iterrows():
                m = MatchupRecord(
                    defender_id=int(row.get("DEF_PLAYER_ID", 0)),
                    defender_name=row.get("DEF_PLAYER_NAME", ""),
                    offender_id=int(row.get("OFF_PLAYER_ID", 0)),
                    offender_name=row.get("OFF_PLAYER_NAME", ""),
                    season=season,
                    possessions=int(row.get("POSS", 0)),
                    matchup_minutes=float(row.get("PARTIAL_POSS", 0)),
                    player_pts=float(row.get("PLAYER_PTS", 0)),
                    player_fg_pct=float(row.get("PLAYER_PCT_PLUS_MINUS", 0)),
                )
                matchups.append(m)

            from dataclasses import asdict
            self.cache.put(
                "matchup_stats", cache_key,
                [asdict(m) for m in matchups],
            )
            return matchups
        except Exception as e:
            logger.warning(f"Failed to fetch matchup stats: {e}")
            return []

    # ==================================================================
    # 7. Today's Schedule
    # ==================================================================

    def fetch_schedule_today(self) -> list[Game]:
        """
        Fetch today's NBA game schedule.
        """
        today = date.today().isoformat()
        cache_key = f"schedule_{today}"
        cached = self.cache.get("schedule", cache_key)
        if cached:
            return [Game(**g) for g in cached]

        from nba_api.stats.endpoints import scoreboardv2

        _sleep()
        sb = scoreboardv2.ScoreboardV2(game_date=today)
        df = sb.get_data_frames()[0]  # GameHeader

        games: list[Game] = []
        for _, row in df.iterrows():
            g = Game(
                game_id=str(row["GAME_ID"]),
                date=today,
                home_team_id=int(row["HOME_TEAM_ID"]),
                away_team_id=int(row["VISITOR_TEAM_ID"]),
            )
            games.append(g)

        from dataclasses import asdict
        self.cache.put("schedule", cache_key, [asdict(g) for g in games])
        return games

    # ==================================================================
    # 8. Historical Game Results (for model training)
    # ==================================================================

    def fetch_game_results(self, season: str = "2024-25") -> list[Game]:
        """
        Fetch all completed game results for a season.

        Used for training the win-probability model.
        """
        cache_key = f"game_results_{season}"
        cached = self.cache.get("game_results", cache_key)
        if cached:
            return [Game(**g) for g in cached]

        from nba_api.stats.endpoints import leaguegamelog

        # Retry with backoff — the NBA API can drop connections after many requests
        for attempt in range(3):
            try:
                _sleep()
                if attempt > 0:
                    time.sleep(5 * attempt)  # extra backoff on retry
                resp = leaguegamelog.LeagueGameLog(
                    season=season,
                    player_or_team_abbreviation="T",
                    season_type_all_star="Regular Season",
                )
                df = resp.get_data_frames()[0]
                break
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1}/3 failed for game results {season}: {e}")
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))

        # The game log has one row per team per game — we need to pair them
        game_dict: dict[str, dict] = {}
        for _, row in df.iterrows():
            gid = str(row["GAME_ID"])
            matchup = str(row.get("MATCHUP", ""))
            team_id = int(row["TEAM_ID"])
            team_abbr = str(row.get("TEAM_ABBREVIATION", ""))
            pts = int(row.get("PTS", 0))

            if gid not in game_dict:
                game_dict[gid] = {"game_id": gid, "date": str(row.get("GAME_DATE", ""))}

            # "vs." means home, "@" means away
            if " vs. " in matchup:
                game_dict[gid]["home_team_id"] = team_id
                game_dict[gid]["home_team_abbr"] = team_abbr
                game_dict[gid]["home_score"] = pts
            elif " @ " in matchup:
                game_dict[gid]["away_team_id"] = team_id
                game_dict[gid]["away_team_abbr"] = team_abbr
                game_dict[gid]["away_score"] = pts

        games: list[Game] = []
        for gid, gdata in game_dict.items():
            if all(k in gdata for k in ["home_team_id", "away_team_id"]):
                games.append(Game(**gdata))

        from dataclasses import asdict
        self.cache.put("game_results", cache_key, [asdict(g) for g in games])
        return games

    # ==================================================================
    # 9. Team History (for season-target classifier)
    # ==================================================================

    def fetch_team_history(
        self, team_id: int, season: str = "2024-25"
    ) -> TeamHistory:
        """
        Fetch historical context for a team-season pair to feed the
        season-target classifier.

        This aggregates roster age, draft picks, trade activity, and
        win% trajectory.
        """
        cache_key = f"history_{team_id}_{season}"
        cached = self.cache.get("team_history", cache_key)
        if cached:
            return TeamHistory(**cached)

        from nba_api.stats.endpoints import commonteamroster

        _sleep()
        roster = commonteamroster.CommonTeamRoster(
            team_id=team_id,
            season=season,
        )
        df_roster = roster.get_data_frames()[0]

        # Calculate average roster age
        ages = pd.to_numeric(df_roster.get("AGE", pd.Series(dtype=float)), errors="coerce")
        avg_age = float(ages.mean()) if len(ages) > 0 else 0.0

        # Rookie contract estimate: players with <= 4 years experience
        exp = pd.to_numeric(df_roster.get("EXP", pd.Series(dtype=float)), errors="coerce")
        rookie_pct = float((exp <= 4).sum() / len(exp)) if len(exp) > 0 else 0.0

        history = TeamHistory(
            team_id=team_id,
            season=season,
            avg_roster_age=avg_age,
            rookie_contract_pct=rookie_pct,
        )

        from dataclasses import asdict
        self.cache.put("team_history", cache_key, asdict(history))
        return history

    # ==================================================================
    # Utility: Get team ID from abbreviation
    # ==================================================================

    @staticmethod
    def get_team_id(abbreviation: str) -> Optional[int]:
        """Look up a team ID by abbreviation (e.g. 'BOS' → 1610612738)."""
        from nba_api.stats.static import teams

        all_teams = teams.get_teams()
        for t in all_teams:
            if t["abbreviation"].upper() == abbreviation.upper():
                return t["id"]
        return None

    @staticmethod
    def get_all_teams() -> list[dict]:
        """Return all 30 NBA teams as dicts with id, abbreviation, full_name."""
        from nba_api.stats.static import teams
        return teams.get_teams()
