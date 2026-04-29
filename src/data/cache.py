"""
SQLite-backed cache layer for NBA data.

Stores fetched API responses with timestamps so we can avoid redundant calls
and respect rate limits.  Each data category has its own staleness threshold.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

# Default cache database lives in the project's data/ directory
_DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "cache.db"

# Staleness thresholds (seconds)
STALE_THRESHOLDS = {
    "standings":      6 * 3600,    # 6 hours
    "team_stats":     12 * 3600,   # 12 hours
    "player_stats":   12 * 3600,   # 12 hours
    "hustle_stats":   24 * 3600,   # 24 hours
    "matchup_stats":  24 * 3600,   # 24 hours
    "injury_report":  2 * 3600,    # 2 hours — changes frequently on game days
    "schedule":       6 * 3600,    # 6 hours
    "team_history":   7 * 24 * 3600,  # 1 week — rarely changes
    "game_results":   24 * 3600,   # 24 hours
}


class DataCache:
    """Simple key-value cache backed by SQLite."""

    def __init__(self, db_path: Optional[str | Path] = None):
        self.db_path = Path(db_path) if db_path else _DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        """Create the cache table if it doesn't exist."""
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    category   TEXT NOT NULL,
                    cache_key  TEXT NOT NULL,
                    data       TEXT NOT NULL,
                    fetched_at REAL NOT NULL,
                    PRIMARY KEY (category, cache_key)
                )
            """)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, category: str, key: str) -> Optional[Any]:
        """
        Return cached data if it exists and is not stale, else None.

        Parameters
        ----------
        category : str
            One of the keys in STALE_THRESHOLDS (e.g. "standings").
        key : str
            A unique identifier within the category (e.g. "2024-25" or "1610612738").
        """
        threshold = STALE_THRESHOLDS.get(category, 3600)
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT data, fetched_at FROM cache WHERE category = ? AND cache_key = ?",
                (category, key),
            ).fetchone()
        if row is None:
            return None
        data_json, fetched_at = row
        if time.time() - fetched_at > threshold:
            return None  # stale
        return json.loads(data_json)

    def put(self, category: str, key: str, data: Any) -> None:
        """
        Store data in the cache, overwriting any existing entry.

        Parameters
        ----------
        category : str
            Cache category.
        key : str
            Unique key within the category.
        data : Any
            Must be JSON-serializable.
        """
        data_json = json.dumps(data)
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cache (category, cache_key, data, fetched_at)
                VALUES (?, ?, ?, ?)
                """,
                (category, key, data_json, time.time()),
            )

    def invalidate(self, category: str, key: Optional[str] = None) -> None:
        """Remove entries from the cache."""
        with self._get_conn() as conn:
            if key:
                conn.execute(
                    "DELETE FROM cache WHERE category = ? AND cache_key = ?",
                    (category, key),
                )
            else:
                conn.execute("DELETE FROM cache WHERE category = ?", (category,))

    def clear_all(self) -> None:
        """Nuke the entire cache."""
        with self._get_conn() as conn:
            conn.execute("DELETE FROM cache")

    def stats(self) -> dict[str, int]:
        """Return count of entries per category."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT category, COUNT(*) FROM cache GROUP BY category"
            ).fetchall()
        return {cat: count for cat, count in rows}
