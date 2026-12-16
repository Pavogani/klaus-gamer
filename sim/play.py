"""Stand-in game loop: plays one agent on the stand-in games, the way the Data tab
describes the real harness.

- 20 frames per second; a decision point every 4 frames (200 ms).
- The game never waits. The agent's real thinking time is charged in game frames,
  so the run is faster than real time but a slow agent still loses time. Pass
  --latency-ms to charge a fixed time instead, for repeatable regression runs.
- A reply takes effect at the first decision point after it arrives.
- A decision slower than 90 s ends the game at its best score so far.
- One agent instance plays every game back to back; obs.elapsed_s restarts near 0.

Usage:
    python -m sim.play --agent klaus_gamer/agent.py --game dash_runner --minutes 1
    python -m sim.play --agent oracle --game all --minutes 2
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .games.catalog import GAMES
from .inputs import FRAME_MS, InputExecutor
from .protocol import Action, Observation, default_tools

FPS = 1000 // FRAME_MS
DECISION_EVERY = 4
DECISION_TIMEOUT_S = 90.0


def jpeg(img, quality=80) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


@dataclass
class GameResult:
    game_id: str
    best_value: float
    episodes: int
    decisions: int
    refused: int
    mean_latency_ms: float
    timed_out: bool = False
    notes: list = field(default_factory=list)


class OracleAgent:
    """Reads game state directly; used only to calibrate the 'human' level."""
    def __init__(self):
        self.game = None

    def step(self, obs, tools):
        return self.game.oracle() if self.game else Action("skip", {})


class NoopAgent:
    def step(self, obs, tools):
        return Action("skip", {})


def load_agent(spec: str):
    if spec == "oracle":
        return OracleAgent()
    if spec == "noop":
        return NoopAgent()
    path = Path(spec).resolve()
    sys.path.insert(0, str(path.parent.parent))
    mod_spec = importlib.util.spec_from_file_location("submitted_agent", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod.Agent()


def play_game(agent, game_id: str, minutes: float, seed: int = 0,
              latency_ms: float | None = None, verbose: bool = False) -> GameResult:
    game = GAMES[game_id](seed=seed)
    if isinstance(agent, OracleAgent):
        agent.game = game
    ex = InputExecutor(game.width, game.height)
    tools = default_tools(game.width, game.height)
    total_frames = int(minutes * 60 * FPS)
    frame = 0
    best = 0.0
    decisions = refused = 0
    lat_sum = 0.0
    last_status = None
    history_pool: list = []    # (elapsed_s, jpeg)
    recent: list = []          # last DECISION_EVERY rendered frames, as (elapsed_s, image)
    timed_out = False

    def advance(to_frame: int):
        nonlocal frame, best
        while frame < to_frame and frame < total_frames:
            fi = ex.tick(frame)
            game.tick(fi)
            best = max(best, game.value)
            frame += 1
            if frame % DECISION_EVERY == 0:
                history_pool.append((frame / FPS, jpeg(game.render(), 60)))
            if to_frame - frame < DECISION_EVERY:
                recent.append((frame / FPS, game.render()))

    advance(DECISION_EVERY)
    while frame < total_frames:
        cur = game.render()
        frames = [(t, jpeg(im)) for t, im in recent[-DECISION_EVERY:]] or [(frame / FPS, jpeg(cur))]
        recent.clear()
        hist = history_pool[:-1]
        if len(hist) > 8:
            stepk = len(hist) / 8
            hist = [hist[int(i * stepk)] for i in range(8)]
        history_pool.clear()
        obs = Observation(
            image=jpeg(cur), frames=frames, history=hist,
            info={**game.brief(), "remaining_s": (total_frames - frame) / FPS,
                  "width": game.width, "height": game.height, "fps": FPS},
            last_action=last_status, elapsed_s=frame / FPS, frame=frame,
        )
        t0 = time.perf_counter()
        try:
            action = agent.step(obs, tools)
        except Exception as exc:  # an exception plays skip
            action = Action("skip", {})
            last_status = {"ok": False, "error": f"exception: {exc!r}"}
        took = time.perf_counter() - t0
        charged = (latency_ms / 1000.0) if latency_ms is not None else took
        decisions += 1
        lat_sum += took * 1000
        if charged > DECISION_TIMEOUT_S:
            timed_out = True
            break
        lag_frames = int(charged * FPS) + 1
        effect = frame + DECISION_EVERY * max(1, -(-lag_frames // DECISION_EVERY))
        advance(effect)
        if not isinstance(action, Action):
            action = Action("skip", {})
            last_status = {"ok": False, "error": "unusable reply"}
        else:
            last_status = ex.apply(action, frame)
        if not last_status.get("ok", True):
            refused += 1
        if verbose and decisions % 50 == 0:
            print(f"  [{game_id}] t={frame / FPS:6.1f}s best={best:.1f} ep={game.episodes}", flush=True)
    return GameResult(game_id, best, game.episodes, decisions, refused,
                      lat_sum / max(1, decisions), timed_out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="klaus_gamer/agent.py")
    ap.add_argument("--game", default="all")
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latency-ms", type=float, default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    agent = load_agent(a.agent)
    ids = list(GAMES) if a.game == "all" else a.game.split(",")
    out = []
    for gid in ids:
        r = play_game(agent, gid, a.minutes, a.seed, a.latency_ms, a.verbose)
        out.append(r.__dict__)
        print(json.dumps(r.__dict__), flush=True)
    return out


if __name__ == "__main__":
    main()
