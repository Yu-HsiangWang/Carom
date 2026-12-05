"""LLM code-writing agents: ``carom-codegen --llm claude --prompt p2_tactics_cot``.

Writes every round's program and report to ``data/results/codegen/<llm>/<prompt>/``;
``--rules arena`` uses the showcase rules and writes to ``data/results/codegen_arena/``.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import logging
from pathlib import Path

import torch
from dotenv import find_dotenv, load_dotenv

from carom.agents.codegen.backends import make_backend
from carom.agents.codegen.refine import refine
from carom.agents.codegen.spec import ARENA_PROMPTS, PROMPTS
from carom.env.config import arena_config

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Run the refinement loop for one LLM and one or more prompt designs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", choices=["claude", "qwen"], required=True)
    parser.add_argument("--rules", choices=["classic", "arena"], default="classic")
    parser.add_argument("--prompt", nargs="+", default=None,
                        choices=list(PROMPTS) + list(ARENA_PROMPTS))
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--opponents", nargs="+", default=["random", "chaser", "sniper", "kiter"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    load_dotenv(find_dotenv(usecwd=True))  # ANTHROPIC_API_KEY from a gitignored env file
    torch.set_num_threads(2)
    backend = make_backend(args.llm)
    arena = args.rules == "arena"
    prompts = ARENA_PROMPTS if arena else PROMPTS
    out = args.out or Path("data/results/codegen_arena" if arena else "data/results/codegen")
    # Every prompt design (default: all of them) gets its own refinement loop: the LLM writes a
    # program, games against the bots score it, and the report goes into the next request.
    for prompt in args.prompt or list(prompts):
        summary = refine(backend, prompt, args.rounds, out / args.llm / prompt,
                         opponents=args.opponents, games=args.games, device=args.device,
                         cfg=arena_config() if arena else None, prompts=prompts)
        logger.info("%s %s: best round %s score %s", args.llm, prompt, summary["best_round"],
                    summary["best_score"])


if __name__ == "__main__":
    main()
