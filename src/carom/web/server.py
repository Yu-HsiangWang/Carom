"""The FastAPI web app: play against the trained tanks, watch two agents duel, or watch a
showcase of up to seven agents, each match streamed over one WebSocket at the tick rate.

HTTP routes serve the page, the opponent list, the map editor's checks, ``/healthz`` and
``/metrics``. Production touches: a per-client rate limit, a session cap, an idle timeout, input
validation, structured JSON logs and an LRU model cache. Matches between Arena v2 agents run on
``BrawlArena`` (``web/brawl_*.py``); the rest keep the Arena v1 or classic rules.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import asyncio
import json
import logging
import random
import time
from collections import deque
from pathlib import Path
from typing import Any

import torch
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from carom import __version__
from carom.env.brawl_maps import BRAWL_MAP_PATH
from carom.env.config import EnvConfig
from carom.env.ffa import DeathmatchConfig
from carom.env.maps import load_maps
from carom.eval.controllers import Controller
from carom.web.brawl_common import is_arena2
from carom.web.brawl_duel import BrawlGameSession
from carom.web.brawl_showcase import BrawlShowcaseSession
from carom.web.custom_map import (
    custom_map,
    decode_grid,
    encode_grid,
    map_problems,
    map_rules,
)
from carom.web.game_log import append_game
from carom.web.model_cache import ModelCache, load_registry
from carom.web.protocol import HumanInput, OverlayRequest, parse_message
from carom.web.ratelimit import TokenBucket
from carom.web.rules import game_config, rules_payload, setup_error
from carom.web.session import GameSession
from carom.web.showcase import ShowcaseSession

__all__ = ["create_app", "game_config", "rules_payload"]
logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
NO_CACHE = {"Cache-Control": "no-cache"}  # the browser re-checks; an unchanged file is a 304


def _log(event: str, **fields: Any) -> None:
    """One structured log line: a JSON object with the event name and its fields."""
    record: dict[str, Any] = {"event": event}
    record.update(fields)
    logger.info(json.dumps(record))


class _RecheckedFiles(StaticFiles):
    """Static files the browser re-checks on every load, so a new release never runs a cached
    older script next to a new page (the map editor's page with an older ``game.js``)."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers.update(NO_CACHE)
        return response


async def _refuse(ws: WebSocket, msg: str) -> None:
    """Accept the socket only to say why the match can't start, then close it (a socket
    closed before it is accepted reaches the browser as a bare HTTP 403)."""
    await ws.accept()
    await ws.send_json({"type": "error", "msg": msg})
    await ws.close(code=1008)
    _log("refused", reason=msg)


def _agent_ids(agents: str) -> list[str]:
    """The first seven agent ids of a comma-separated lineup (empty ids skipped)."""
    ids = []
    for agent_id in agents.split(","):
        if agent_id:
            ids.append(agent_id)
    return ids[:7]


def _duel_session(cache: ModelCache, game_cfg: EnvConfig, bank: torch.Tensor, map_idx: int,
                  agent_a: str, opponent: str, ctrl_a: Controller | None,
                  ctrl_b: Controller) -> GameSession | BrawlGameSession:
    """The Play or Watch session on one map (on ``BrawlArena`` under the Arena v2 rules).

    Args:
        cache: The model cache (registry entries: display names, colours, System-0 aim).
        game_cfg: Rules of the match (``rules.game_config``).
        bank: Map bank, shape [n_maps, size, size].
        map_idx: Index of the map in ``bank``.
        agent_a: Tank 0's agent in Watch (ignored in Play, where a person drives tank 0).
        opponent: Tank 1's agent.
        ctrl_a: Tank 0's controller (None: a person drives it).
        ctrl_b: Tank 1's controller.

    Returns:
        The session; its arena's seed is drawn from ``random``.
    """
    entry_b = cache.entries[opponent]
    entry_a = cache.entries.get(agent_a, entry_b)
    names = ("You" if ctrl_a is None else entry_a.get("label", entry_a["id"]),
             entry_b.get("label", opponent))
    colors = ("#0f766e" if ctrl_a is None else entry_a.get("color", "#2b6cb0"),
              entry_b.get("color", "#c53030"))
    if is_arena2(game_cfg):
        return BrawlGameSession(ctrl_b, bank[map_idx: map_idx + 1], game_cfg,
                                seed=random.randrange(2**31), controller_a=ctrl_a,
                                names=names, colors=colors,
                                aim=(entry_a.get("system0") == "aim",
                                     entry_b.get("system0") == "aim"))
    return GameSession(ctrl_b, bank[map_idx], game_cfg, seed=random.randrange(2**31),
                       controller_a=ctrl_a, names=names, colors=colors)


def _showcase_session(entries: list[dict[str, Any]], cache: ModelCache, bank: torch.Tensor,
                      game_cfg: EnvConfig, seed: int,
                      rounds: int) -> ShowcaseSession | BrawlShowcaseSession:
    """A showcase: brawls on ``BrawlArena`` under the Arena v2 rules, else timed deathmatches.

    Args:
        entries: Registry entries of the lineup, one tank each.
        cache: The model cache (makes the controllers).
        bank: Map bank, shape [n_maps, size, size].
        game_cfg: Rules of the matches (``rules.game_config``).
        seed: Seed of the session.
        rounds: Number of matches to play.

    Returns:
        The session, with its first match started.
    """
    if is_arena2(game_cfg):
        return BrawlShowcaseSession(entries, cache, bank, game_cfg, seed, rounds)
    # A 3:00 deathmatch at the default 60 s duel length (respawn after 5 s).
    deathmatch = DeathmatchConfig(match_steps=3 * game_cfg.max_steps)
    return ShowcaseSession(entries, cache, bank, game_cfg, seed, rounds, deathmatch)


def create_app(
    registry_path: Path,
    log_path: Path,
    max_sessions: int = 8,
    rate_per_min: int = 5,
    idle_timeout_s: float = 60.0,
    cfg: EnvConfig | None = None,
    tick_hz: float = 15.0,
) -> FastAPI:
    """Build the app (all state lives in this closure, so tests get isolated apps).

    Args:
        registry_path: The opponent registry (``models/registry.json``).
        log_path: JSON-lines log of finished Play and Watch games (``game_log.py``).
        max_sessions: Most matches running at once.
        rate_per_min: New matches one client may start per minute.
        idle_timeout_s: A Play game ends after this long without input from the person.
        cfg: Base rules (default ``EnvConfig()``); each match adapts them to its lineup.
        tick_hz: Frames streamed per second (one control step per frame, more in a sped-up
            showcase).

    Returns:
        The FastAPI app.
    """
    cfg = cfg if cfg is not None else EnvConfig()
    torch.set_num_threads(1)  # batch-of-one inference: threading overhead dominates
    cache = ModelCache(load_registry(registry_path), cfg)
    maps = load_maps("test_id")
    maze_maps = load_maps("test_ood")  # showcase uses the maze family (the broadcast look)
    brawl_maps = load_maps("test_id", path=BRAWL_MAP_PATH)  # Arena v2: 33 m brawl mazes
    bucket = TokenBucket(rate_per_min)
    stats: dict[str, Any] = {"active_sessions": 0, "total_games": 0, "rate_limited": 0}
    tick_ms: deque[float] = deque(maxlen=2000)  # how long each of the last 2000 ticks took
    app = FastAPI(title="Carom", version=__version__)
    app.mount("/static", _RecheckedFiles(directory=STATIC), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers=NO_CACHE)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/opponents")
    def opponents() -> list[dict[str, Any]]:
        return cache.public()

    # Session counters and the median and 95th-percentile tick time (ms).
    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        latencies = sorted(tick_ms)

        def percentile(q: float) -> float | None:
            if not latencies:
                return None
            return round(latencies[min(len(latencies) - 1, int(q * len(latencies)))], 3)

        reply = dict(stats)
        reply["tick_ms_p50"] = percentile(0.5)
        reply["tick_ms_p95"] = percentile(0.95)
        return reply

    def _match_rules(agents: str) -> EnvConfig:
        """Rules for a comma-separated lineup (its first seven ids); HTTP 400 with the reason
        when no match can be set up."""
        ids = _agent_ids(agents)
        if not ids:
            raise HTTPException(400, "pick at least one agent")
        try:
            return game_config(cache, ids, cfg)
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, setup_error(exc)) from exc

    # The map editor's endpoints below and the `map` parameter of /ws/play: AI-generated
    # with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang.
    @app.get("/api/map_rules")
    def map_rules_for(agents: str) -> dict[str, Any]:
        """Map size and symmetry a match between ``agents`` needs (map editor)."""
        return map_rules(_match_rules(agents))

    @app.get("/api/map_sample")
    def map_sample(agents: str) -> dict[str, Any]:
        """A random held-out map of the right size, to start drawing from."""
        game_cfg = _match_rules(agents)
        bank = brawl_maps if is_arena2(game_cfg) else maps
        grid = bank[random.randrange(len(bank))]
        reply = dict(map_rules(game_cfg))
        reply["map"] = encode_grid(grid)
        return reply

    @app.post("/api/map_check")
    def map_check(body: dict[str, Any] = Body(...)) -> dict[str, Any]:  # noqa: B008
        """Whether a drawn map can host a match between ``body["agents"]`` and why not."""
        game_cfg = _match_rules(",".join(body.get("agents") or []))
        reply = dict(map_rules(game_cfg))
        try:
            grid = decode_grid(str(body.get("map", "")), game_cfg.grid_size)
        except ValueError as exc:
            reply["ok"] = False
            reply["problems"] = [str(exc)]
            return reply
        problems = map_problems(grid, game_cfg)
        reply["ok"] = not problems
        reply["problems"] = problems
        return reply

    @app.websocket("/ws/play")
    async def play(ws: WebSocket) -> None:
        """One match: Play (a person vs an agent), Watch (two agents) or a showcase. The query
        string picks the mode, the agents, a drawn map and the overlays."""
        client = ws.client.host if ws.client else "unknown"
        query = ws.query_params
        # Turn the match away when the server is full or this client started too many.
        if stats["active_sessions"] >= max_sessions or not bucket.allow(client, time.monotonic()):
            stats["rate_limited"] += 1
            _log("rejected", client_kind="ws")
            await ws.close(code=1008)
            return
        mode, opponent = query.get("mode", "play"), query.get("opponent", "random")
        if mode == "showcase":
            await _showcase(ws, query)
            return
        # In Watch, tank 0's agent comes in the query as ``opponent_b`` (tank 1 is ``opponent``).
        agent_a = query.get("opponent_b", opponent)
        try:  # rules first: a refused match must not start an LLM program's sandbox worker
            ids = [opponent]
            if mode == "watch":
                ids.append(agent_a)
            game_cfg = game_config(cache, ids, cfg)
            drawn = custom_map(query["map"], game_cfg) if query.get("map") else None
            ctrl_b = cache.controller(opponent)
            ctrl_a = cache.controller(agent_a) if mode == "watch" else None
        except (KeyError, ValueError) as exc:
            await _refuse(ws, setup_error(exc))
            return
        await ws.accept()
        stats["active_sessions"] += 1
        # The drawn map, or a random held-out map of the rule set's family.
        if drawn is not None:
            bank = drawn
        elif is_arena2(game_cfg):
            bank = brawl_maps
        else:
            bank = maps
        map_idx = random.randrange(len(bank))
        session = _duel_session(cache, game_cfg, bank, map_idx, agent_a, opponent, ctrl_a,
                                ctrl_b)
        session.show_rehearsal = query.get("rehearse") == "1"
        session.reflex = query.get("reflex", "1") != "0"  # on unless the viewer turns it off
        lock = asyncio.Lock()  # one send at a time: the reader below sends errors too
        # What the reader last heard: the input to play ("inp"), when it came ("seen", for the
        # idle timeout) and whether the socket has gone ("gone").
        latest: dict[str, Any] = {"inp": HumanInput(), "seen": time.monotonic(), "gone": False}

        async def send(msg: dict[str, Any]) -> None:
            async with lock:
                await ws.send_json(msg)

        async def reader() -> None:
            """Read the client's messages until it leaves: input frames and overlay switches."""
            try:
                while True:
                    text = await ws.receive_text()
                    try:
                        msg = parse_message(text)
                    except ValueError as exc:
                        await send({"type": "error", "msg": str(exc)})
                        continue
                    if isinstance(msg, OverlayRequest):
                        session.show_rehearsal = msg.rehearse
                    else:
                        latest["inp"] = msg
                        latest["seen"] = time.monotonic()
            except (WebSocketDisconnect, RuntimeError):
                latest["gone"] = True

        task = asyncio.create_task(reader())
        map_id: int | str = "custom" if drawn is not None else map_idx
        _log("session_start", opponent=opponent, mode=mode, map=map_id)
        try:
            walls = session.walls()
            client_cfg: dict[str, Any] = {"grid": cfg.grid_size, "radius": cfg.tank_radius,
                                          "hz": tick_hz, "max_steps": cfg.max_steps}
            client_cfg.update(rules_payload(game_cfg))  # its "grid" (the match's map size) wins
            await send({"type": "init", "walls": walls, "opponent": opponent, "mode": mode,
                        "reflex": session.reflex, "cfg": client_cfg})
            while not session.done and not latest["gone"]:
                # 1. one control step, in a worker thread so the event loop stays free
                t0 = time.perf_counter()
                frame = await asyncio.to_thread(session.tick, latest["inp"])
                tick_ms.append((time.perf_counter() - t0) * 1000.0)
                # 2. a finished game is logged before its frame is sent: the client may leave
                #    right after it
                if session.done:
                    stats["total_games"] += 1
                    record: dict[str, Any] = {"ts": time.time(), "opponent": opponent,
                                              "mode": mode, "map": map_id,
                                              "cfg_version": __version__}
                    record.update(session.summary())
                    append_game(log_path, record)
                    _log("game_end", opponent=opponent, mode=mode, winner=session.winner)
                # 3. send the frame
                await send(frame)
                if session.done:
                    break
                # 4. end a Play game whose person stopped sending input
                if mode == "play" and time.monotonic() - latest["seen"] > idle_timeout_s:
                    _log("idle_timeout", opponent=opponent)
                    break
                # 5. sleep out the rest of the tick to hold tick_hz
                await asyncio.sleep(max(0.0, 1.0 / tick_hz - (time.perf_counter() - t0)))
            if session.done:
                await ws.close()
        except (WebSocketDisconnect, RuntimeError):
            _log("disconnect", opponent=opponent)
        finally:
            task.cancel()
            stats["active_sessions"] -= 1  # first: a cancelled handler stops at the next await
            await asyncio.to_thread(session.close)

    async def _showcase(ws: WebSocket, query: Any) -> None:
        """A showcase: up to seven agents in back-to-back matches, for viewers only."""
        ids = _agent_ids(query.get("agents", ""))
        rounds = max(1, min(200, int(query.get("rounds", "20"))))  # matches, 1 to 200
        speed = max(1, min(8, int(query.get("speed", "1"))))  # control steps per tick, 1 to 8
        try:
            entries = []
            for agent_id in ids:
                entries.append(cache.entries[agent_id])
            game_cfg = game_config(cache, ids, cfg)
            drawn = custom_map(query["map"], game_cfg) if query.get("map") else None
        except (KeyError, ValueError) as exc:
            await _refuse(ws, setup_error(exc))
            return
        if len(entries) < 2:
            await _refuse(ws, "a showcase needs at least 2 agents")
            return
        await ws.accept()
        stats["active_sessions"] += 1
        # The drawn map, or the rule set's bank; each match draws its map from it.
        if drawn is not None:
            bank = drawn
        elif is_arena2(game_cfg):
            bank = brawl_maps
        else:
            bank = maze_maps
        session = await asyncio.to_thread(_showcase_session, entries, cache, bank, game_cfg,
                                          random.randrange(2**31), rounds)
        session.show_rehearsal = query.get("rehearse") == "1"
        session.reflex = query.get("reflex", "1") != "0"
        lock = asyncio.Lock()

        async def send(msg: dict[str, Any]) -> None:
            async with lock:
                await ws.send_json(msg)

        async def reader() -> None:  # viewers can only switch overlays
            try:
                while True:
                    text = await ws.receive_text()
                    try:
                        msg = parse_message(text)
                    except ValueError as exc:
                        await send({"type": "error", "msg": str(exc)})
                        continue
                    if isinstance(msg, OverlayRequest):
                        session.show_rehearsal = msg.rehearse
            except (WebSocketDisconnect, RuntimeError):
                pass

        task = asyncio.create_task(reader())
        _log("showcase_start", agents=ids, rounds=rounds,
             map="bank" if drawn is None else "custom")
        try:
            agents = session.agents()
            walls = session.round_start()["walls"]
            client_cfg: dict[str, Any] = {"grid": cfg.grid_size, "radius": cfg.tank_radius,
                                          "hz": tick_hz}
            client_cfg.update(rules_payload(game_cfg))  # its "grid" (the match's map size) wins
            await send({"type": "init", "mode": "showcase", "agents": agents,
                        "reflex": session.reflex, "walls": walls, "round": 1, "rounds": rounds,
                        "cfg": client_cfg})
            while not session.done:
                # 1. advance `speed` control steps in a worker thread (timed)
                t0 = time.perf_counter()
                messages = await asyncio.to_thread(session.tick, speed)
                tick_ms.append((time.perf_counter() - t0) * 1000.0)
                # 2. send a state frame, or the round_end (and round_start) of a finished match
                for msg in messages:
                    await send(msg)
                # 3. sleep out the rest of the tick to hold tick_hz
                await asyncio.sleep(max(0.0, 1.0 / tick_hz - (time.perf_counter() - t0)))
            await send({"type": "end", "scoreboard": session.board})
            stats["total_games"] += session.round
            await ws.close()
        except (WebSocketDisconnect, RuntimeError):
            _log("disconnect", mode="showcase")
        finally:
            task.cancel()
            stats["active_sessions"] -= 1
            await asyncio.to_thread(session.close)

    return app
