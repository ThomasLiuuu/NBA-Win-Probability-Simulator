"""
Data fetch / smoke test script.

Usage:
    python scripts/fetch_data.py          # Quick smoke test
    python scripts/fetch_data.py --full   # Fetch all data for current season
"""

import argparse
import logging
import sys
from pathlib import Path

# Fix Windows console encoding for player names with accented characters
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.fetchers import NBADataFetcher


def main():
    parser = argparse.ArgumentParser(description="Fetch NBA data")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Fetch all data (standings, stats, injuries, etc.)",
    )
    parser.add_argument(
        "--season",
        default="2024-25",
        help="NBA season",
    )
    parser.add_argument(
        "--team",
        default="BOS",
        help="Team abbreviation for smoke test",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    fetcher = NBADataFetcher()

    print("=" * 50)
    print("NBA Data Fetcher")
    print("=" * 50)

    # 1. Standings
    print("\n[*] Fetching standings...")
    standings = fetcher.fetch_team_standings(args.season)
    print(f"  [OK] {len(standings)} teams loaded")
    for t in standings[:5]:
        print(f"     {t.abbreviation}: {t.wins}-{t.losses} ({t.win_pct:.3f})")
    if len(standings) > 5:
        print(f"     ... and {len(standings) - 5} more")

    # 2. Team stats
    print("\n[*] Fetching team advanced stats...")
    team_stats = fetcher.fetch_team_stats(args.season)
    print(f"  [OK] {len(team_stats)} teams loaded")
    for ts in team_stats[:3]:
        print(f"     Team {ts.team_id}: ORtg={ts.off_rating:.1f}, DRtg={ts.def_rating:.1f}, Pace={ts.pace:.1f}")

    # 3. Player stats for one team
    team_id = fetcher.get_team_id(args.team)
    if team_id:
        print(f"\n[*] Fetching player stats for {args.team}...")
        players = fetcher.fetch_player_stats(team_id, args.season)
        print(f"  [OK] {len(players)} players loaded")
        for p in players[:5]:
            print(f"     {p.full_name}: {p.minutes:.1f} min, {p.points:.1f} pts, TS%={p.ts_pct:.3f}")

    # 4. Injury report
    print("\n[*] Fetching injury report...")
    injuries = fetcher.fetch_injury_report()
    print(f"  [OK] {len(injuries)} injuries reported")
    for inj in injuries[:5]:
        print(f"     {inj.player_name} ({inj.team_abbreviation}): {inj.status.value} - {inj.reason}")

    if args.full:
        # 5. Hustle stats
        print("\n[*] Fetching hustle stats...")
        hustle = fetcher.fetch_hustle_stats(args.season)
        print(f"  [OK] {len(hustle)} player hustle records")

        # 6. Today's schedule
        print("\n[*] Fetching today's schedule...")
        games = fetcher.fetch_schedule_today()
        if games:
            all_teams = fetcher.get_all_teams()
            id_to_name = {t["id"]: t["full_name"] for t in all_teams}
            for g in games:
                home = id_to_name.get(g.home_team_id, "?")
                away = id_to_name.get(g.away_team_id, "?")
                print(f"     {away} @ {home}")
        else:
            print("  No games today")

    # Cache stats
    print(f"\n[*] Cache stats: {fetcher.cache.stats()}")
    print("\n[OK] Data fetch complete!")


if __name__ == "__main__":
    main()
