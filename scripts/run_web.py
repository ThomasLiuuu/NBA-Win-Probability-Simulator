"""
Start the NBA Win Probability Dashboard web server.

Usage:
    python scripts/run_web.py
    python scripts/run_web.py --port 8080
    python scripts/run_web.py --no-debug
"""

import argparse
import logging
import sys
from pathlib import Path

# Fix Windows console encoding
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from web.app import app


def main():
    parser = argparse.ArgumentParser(description="NBA Dashboard Web Server")
    parser.add_argument("--port", type=int, default=5000, help="Port (default: 5000)")
    parser.add_argument("--host", default="0.0.0.0", help="Host (default: 0.0.0.0)")
    parser.add_argument("--no-debug", action="store_true", help="Disable debug mode")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    print()
    print("=" * 58)
    print("  NBA Win Probability Dashboard")
    print("=" * 58)
    print(f"  Open in browser: http://localhost:{args.port}")
    print("=" * 58)
    print()

    app.run(
        host=args.host,
        port=args.port,
        debug=not args.no_debug,
    )


if __name__ == "__main__":
    main()
