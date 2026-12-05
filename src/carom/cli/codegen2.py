"""Arena v2 programs from Claude models: one request each, automatic repairs only.

``carom-codegen2 --model fable --opponents runs/E10_*/final.pt``
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import logging
from pathlib import Path

import torch
from dotenv import find_dotenv, load_dotenv

from carom.agents.codegen.backends import ClaudeBackend
from carom.agents.codegen.generate2 import generate
from carom.agents.codegen.spec2 import ARENA2_INSTRUCTIONS, arena2_prompt
from carom.env.brawl_maps import BRAWL_MAP_PATH
from carom.env.maps import load_maps

logger = logging.getLogger(__name__)
MODELS = {"fable": "claude-fable-5-2", "opus": "claude-opus-5-5", "sonnet": "claude-sonnet-5-5"}


def main(argv: list[str] | None = None) -> None:
    """Generate, repair and save one program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-tokens", type=int, default=128_000)
    parser.add_argument("--max-repairs", type=int, default=2)
    parser.add_argument("--opponents", nargs="+", required=True, help="network checkpoints")
    parser.add_argument("--seconds", type=float, default=30.0, help="smoke match length")
    parser.add_argument("--out", type=Path, default=Path("data/results/codegen_v2"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    load_dotenv(find_dotenv(usecwd=True))  # ANTHROPIC_API_KEY from a gitignored env file
    torch.set_num_threads(2)
    backend = ClaudeBackend(model=MODELS[args.model], effort=args.effort,
                            max_tokens=args.max_tokens)
    # One request with the Arena v2 rules; a program that fails the sandbox check or the smoke
    # match against --opponents goes back with the error, at most --max-repairs times.
    summary = generate(backend, arena2_prompt() + ARENA2_INSTRUCTIONS, args.out / args.model,
                       args.opponents, load_maps("val", path=BRAWL_MAP_PATH)[:16],
                       args.max_repairs, args.seconds)
    logger.info("%s: saved=%s lines=%s cost=$%.2f", args.model, summary["saved"],
                summary["lines"], summary["usd"])


if __name__ == "__main__":
    main()
