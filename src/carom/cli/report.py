"""Human play-test report: ``carom-report --games data/human_games/games.jsonl
--doc docs/evaluation.md --out data/results/human_games.json``.

Summarizes the web app's Play-mode games per opponent, from the human's side, writes the
summary as JSON, and rewrites only the text between the HUMAN_TABLE markers (§6 of the
evaluation doc), so running it again after more games is safe.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

START, END = "<!-- HUMAN_TABLE_START -->", "<!-- HUMAN_TABLE_END -->"
DEFAULT_DOC = Path("docs/evaluation.md")  # the full results; the README links to it
EMPTY = ("*No human games logged yet. The web app appends every finished Play-mode game to "
         "`data/human_games/games.jsonl`.*")


def load_games(path: Path) -> list[dict[str, Any]]:
    """Every record in the JSONL game log; a missing file means no games."""
    path = Path(path)
    if not path.exists():
        return []
    games = []
    for line in path.read_text().splitlines():
        if line.strip():  # skip blank lines
            games.append(json.loads(line))
    return games


def load_labels(registry: Path) -> dict[str, str]:
    """Entry id -> display label from ``models/registry.json`` (empty if it is absent)."""
    registry = Path(registry)
    if not registry.exists():
        return {}
    labels = {}
    for e in json.loads(registry.read_text()):
        labels[e["id"]] = e.get("label") or e["id"]
    return labels


def _total(games: list[dict[str, Any]], key: str) -> int:
    """Sum of ``key`` over the games (a missing value counts as 0)."""
    total = 0
    for g in games:
        total += int(g.get(key) or 0)
    return total


def _count_winner(games: list[dict[str, Any]], winner: str) -> int:
    """How many of the games have ``winner`` (``human``, ``draw``, ...) as their winner."""
    count = 0
    for g in games:
        if g.get("winner") == winner:
            count += 1
    return count


def _ratio(num: float, den: float) -> float | None:
    """``num / den``, or None when ``den`` is 0."""
    return num / den if den else None


def _most_played_first(item: tuple[str, list[dict[str, Any]]]) -> tuple[int, str]:
    """Sort key for an (opponent, games) pair: most games first, then by opponent id."""
    opponent, games = item
    return (-len(games), opponent)


def summarize(games: list[dict[str, Any]], labels: dict[str, str] | None = None) -> dict[str, Any]:
    """Results of Play-mode games per opponent, most-played first. ``human_score`` counts a
    draw as half a win; accuracies are hits per shot (None when nobody fired)."""
    labels = labels or {}
    play = []
    for g in games:
        if g.get("mode") == "play":
            play.append(g)
    by_opponent: dict[str, list[dict[str, Any]]] = {}
    for g in play:
        by_opponent.setdefault(str(g["opponent"]), []).append(g)
    rows = []
    for opp, gs in sorted(by_opponent.items(), key=_most_played_first):
        n = len(gs)
        wins = _count_winner(gs, "human")
        draws = _count_winner(gs, "draw")
        human_accuracy = _ratio(_total(gs, "human_hits"), _total(gs, "human_shots"))
        agent_accuracy = _ratio(_total(gs, "agent_hits"), _total(gs, "agent_shots"))
        durations = []
        for g in gs:
            durations.append(float(g.get("duration_s") or 0.0))
        rows.append({
            "opponent": opp, "label": labels.get(opp, opp), "games": n,
            "wins": wins, "draws": draws, "losses": n - wins - draws,
            "human_score": (wins + 0.5 * draws) / n,
            "human_accuracy": human_accuracy,
            "agent_accuracy": agent_accuracy,
            "mean_duration_s": sum(durations) / n,
        })
    stamps = []  # the games' Unix timestamps, where logged
    for g in play:
        if g.get("ts"):
            stamps.append(float(g["ts"]))
    return {"games": len(play), "first_ts": min(stamps, default=None),
            "last_ts": max(stamps, default=None), "opponents": rows}


def _pct(x: float | None) -> str:
    """A share as a whole percentage, or a dash for None."""
    return "–" if x is None else f"{100 * x:.0f}%"


def _day(ts: float) -> str:
    """A Unix timestamp as a local ``YYYY-MM-DD`` date."""
    return time.strftime("%Y-%m-%d", time.localtime(ts))


def render_table(summary: dict[str, Any]) -> str:
    """The Markdown block for the evaluation doc. It depends only on the games, so it is
    stable across re-runs."""
    if not summary["games"]:
        return EMPTY
    span = _day(summary["first_ts"]), _day(summary["last_ts"])
    when = span[0] if span[0] == span[1] else f"{span[0]} to {span[1]}"
    lines = [
        f"{summary['games']} Play-mode games against the agents, {when}. A small qualitative "
        "check: score counts a draw as half a win, and accuracy is hits per shot.",
        "",
        "| Opponent | Games | Human W–D–L | Human score | Human accuracy | Agent accuracy "
        "| Mean length |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in summary["opponents"]:
        lines.append(
            f"| {r['label']} | {r['games']} | {r['wins']}–{r['draws']}–{r['losses']} "
            f"| {r['human_score']:.2f} | {_pct(r['human_accuracy'])} "
            f"| {_pct(r['agent_accuracy'])} | {r['mean_duration_s']:.0f} s |")
    lines += ["", "*Generated by `carom-report` from `data/human_games/games.jsonl`.*"]
    return "\n".join(lines)


def replace_block(text: str, block: str) -> str:
    """Swap the text between the markers for ``block``; everything else is kept as is."""
    i, j = text.find(START), text.find(END)
    if i < 0 or j < i:
        raise ValueError(f"the document needs {START} followed by {END}")
    return text[: i + len(START)] + "\n" + block.strip("\n") + "\n" + text[j:]


def main(argv: list[str] | None = None) -> None:
    """Summarize the human games and refresh the table in the evaluation doc."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, default=Path("data/human_games/games.jsonl"))
    parser.add_argument("--doc", "--readme", dest="doc", type=Path, default=DEFAULT_DOC,
                        help="the Markdown file whose HUMAN_TABLE block is rewritten "
                             "(--readme is the old name)")
    parser.add_argument("--out", type=Path, default=Path("data/results/human_games.json"))
    parser.add_argument("--registry", type=Path, default=Path("models/registry.json"),
                        help="for display labels; ids are used when it is missing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    summary = summarize(load_games(args.games), load_labels(args.registry))
    doc = replace_block(args.doc.read_text(), render_table(summary))  # fail before writing
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    args.doc.write_text(doc)
    logger.info("%d human games -> %s and %s", summary["games"], args.out, args.doc)


if __name__ == "__main__":
    main()
