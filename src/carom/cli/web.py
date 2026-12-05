"""Serve the game: ``carom-web --port 8000`` then open http://localhost:8000."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import gc
import logging
from pathlib import Path

import uvicorn

from carom.web.server import create_app


def main(argv: list[str] | None = None) -> None:
    """Run the web server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--registry", type=Path, default=Path("models/registry.json"))
    parser.add_argument("--log", type=Path, default=Path("data/human_games/games.jsonl"))
    parser.add_argument("--max-sessions", type=int, default=8)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    app = create_app(args.registry, args.log, max_sessions=args.max_sessions)
    # Python's full garbage collections walk every live object; the ~200k alive now (torch,
    # FastAPI) made each one stall a game tick for 20-40 ms, every 5-20 s of play. Frozen
    # objects are skipped by every later collection (reference counting still frees them).
    gc.collect()
    gc.freeze()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
