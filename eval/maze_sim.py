"""Offline test of the maze skill (s.route): random mazes with dots and ghosts, drawn as small pictures.

    NB=<agent notebook> python eval/maze_sim.py [mazes per kind]        # WRONG=box|none: the player is not given; SKILLS=<other skills.py> compares another version

Timing as in the browser games: 30 ticks a second, a command takes effect 0.2 s after the look, now and then 0.4 s.
A turn key is remembered until the turn is possible (Pac-Man style); in the kind "held" the player only moves while a key
is down. KINDS: ghosts that wander or hunt, as fast as the player or slower, thin or solid walls, none at all. No maze
here is copied from a game.
"""
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flap_sim  # noqa: E402

NS = flap_sim.NS
if os.environ.get("SKILLS"):
    exec("class State:\n    def __init__(s): s.mem, s.t = {}, 0.0\n" + Path(os.environ["SKILLS"]).read_text(encoding="utf-8"), NS)

# ghosts, chance that a ghost hunts at a crossing, ghost moves per 5 player moves, solid walls
KINDS = {"empty": (0, 0.0, 5, False), "wander": (4, 0.0, 5, False), "hunt": (3, 0.6, 4, False), "solid": (4, 0.3, 5, True),
         "held": (3, 0.3, 4, True)}
WRONG = os.environ.get("WRONG", "")                          # "box": the skill gets a wrong place as the player, "none": no player at all
DIRS = {"ArrowUp": (0, -1), "ArrowDown": (0, 1), "ArrowLeft": (-1, 0), "ArrowRight": (1, 0)}
SUB, PX = 5, 6                                                 # ticks per tile, pixels per tile
BLUE, WHITE, YELLOW = (0, 0, 240), (255, 255, 255), (255, 255, 0)
GHOSTS = ((255, 0, 0), (255, 184, 222), (0, 255, 222), (255, 184, 71))


import re  # noqa: E402

_nb = json.loads(next(Path(os.environ["NB"]).parent.glob("*.ipynb")).read_text(encoding="utf-8"))
_src = "\n".join("".join(c["source"]) for c in _nb["cells"] if c["cell_type"] == "code")
for _n in ("Blob", "ctl_blobs"):                               # the agent's own ones
    exec(re.search(rf"^(?:class|def) {_n}\b.*?(?=\n\n\n(?:def|class|[A-Z_]))", _src, re.S | re.M).group(0), NS)
NS["CTL_CELL"], NS["_re"] = int(re.search(r"^CTL_CELL\s*=\s*(\d+)", _src, re.M).group(1)), re


class State(NS["State"]):
    shift = (0.0, 0.0)

    @staticmethod
    def _xy(p):
        return (p.x, p.y) if hasattr(p, "x") else (p[0], p[1])


def maze(rng, nx=9, ny=10):
    """Corridors one tile wide, with loops and without dead ends."""
    free = np.zeros((2 * ny + 1, 2 * nx + 1), bool)
    stack, free[1, 1] = [(1, 1)], True
    while stack:
        x, y = stack[-1]
        go = [(a, b) for a, b in DIRS.values() if 0 < x + 2 * a < 2 * nx and 0 < y + 2 * b < 2 * ny and not free[y + 2 * b, x + 2 * a]]
        if not go:
            stack.pop()
            continue
        a, b = rng.choice(go)
        free[y + b, x + a] = free[y + 2 * b, x + 2 * a] = True
        stack.append((x + 2 * a, y + 2 * b))
    for y in range(1, 2 * ny, 2):
        for x in range(1, 2 * nx, 2):
            shut = [(a, b) for a, b in DIRS.values() if not free[y + b, x + a] and 0 < x + a < 2 * nx and 0 < y + b < 2 * ny]
            if sum(free[y + b, x + a] for a, b in DIRS.values()) == 1 and shut:
                a, b = rng.choice(shut)
                free[y + b, x + a] = True
    return free


def backdrop(free, solid):
    H, W = free.shape
    im = np.zeros((H * PX, W * PX, 3), np.int16)
    for y, x in zip(*np.nonzero(~free)):
        cy, cx = y * PX, x * PX
        if solid:
            im[cy:cy + PX, cx:cx + PX] = BLUE
            continue
        im[cy + 2:cy + 4, cx + 2:cx + 4] = BLUE                # thin lines from wall tile to wall tile
        if x + 1 < W and not free[y, x + 1]:
            im[cy + 2:cy + 4, cx + 2:cx + PX + 4] = BLUE
        if y + 1 < H and not free[y + 1, x]:
            im[cy + 2:cy + PX + 4, cx + 2:cx + 4] = BLUE
    return im


def presses(line, at):
    """'hold A+B 60; hold B 200' as [(start, end, keys)]."""
    out = []
    for op in line.split("; "):
        what, *arg = op.split()
        ms = int(arg[-1]) if arg[-1].isdigit() else 60 if what == "tap" else 400
        out.append((at, at + ms / 1000, arg[0].split("+") if what != "wait" else []))
        at = out[-1][1]
    return out


def play(kind, seed, cap=40.0, miss=0.07):
    n, hunt, pace, solid = KINDS[kind]
    rng, s = random.Random(seed), State()
    free = maze(rng)
    H, W = free.shape
    back, open_ = backdrop(free, solid), lambda x, y: free[y, x]
    x, y = (W // 2) | 1, ((H * 2) // 3) | 1
    me, face, due = [x * SUB, y * SUB], (0, 0), (0, 0)
    dots = {(a, b) for b, a in zip(*np.nonzero(free))} - {(x, y)}
    total, far = len(dots), sorted(((a, b) for a, b in dots if a % 2 and b % 2), key=lambda k: abs(k[0] - x) + abs(k[1] - y))
    foes = [[*(v * SUB for v in rng.choice(far[len(far) // 2:])), (0, 0)] for _ in range(n)]
    look, nxt, now, down, tick, ms = 0.0, None, [], [], 0, []
    seen = []
    while tick < cap * 30 and dots:
        t = tick / 30.0
        if nxt and t >= nxt[1] - 1e-9:
            now, nxt = presses(*nxt), None
        keys = next((k for a, b, k in now if a <= t + 1e-9 < b), [])
        down = [k for k in down if k in keys] + [k for k in keys if k not in down]      # the newest key last
        if down != seen:
            due, seen = DIRS.get(down[-1], due) if down and down[-1] not in seen else due, list(down)
        if t >= look - 1e-9:
            im = back.copy()
            for a, b in dots:
                im[b * PX + 2:b * PX + 4, a * PX + 2:a * PX + 4] = WHITE
            blobs = []
            for (px, py), rgb in [(me, YELLOW)] + [(f[:2], GHOSTS[i % 4]) for i, f in enumerate(foes)]:
                cx, cy = int((px / SUB + 0.5) * PX), int((py / SUB + 0.5) * PX)
                im[max(0, cy - 3):cy + 3, max(0, cx - 3):cx + 3] = rgb
                blobs.append(NS["Blob"](int(cx * 1000 / im.shape[1]), int(cy * 1000 / im.shape[0]),
                                        6000 // im.shape[1], 6000 // im.shape[0], 36, 0, 0, 0, 0))
            s.t, s._cur, t0 = t, im, time.perf_counter()
            who = blobs[0]
            if WRONG:
                who = None if WRONG == "none" else NS["Blob"](500, 337, 40, 40, 36, 0, 0, 0, 0)
            key = s.route(who, WHITE, [BLUE], blobs[1:])
            ms.append(1000 * (time.perf_counter() - t0))
            look += 0.4 if rng.random() < miss else 0.2
            nxt = (key, look)
        on = me[0] % SUB == 0 and me[1] % SUB == 0
        tx, ty = me[0] // SUB, me[1] // SUB
        if kind == "held" and on:                              # the newest key that leads somewhere
            face = next((DIRS[k] for k in reversed(down) if open_(tx + DIRS[k][0], ty + DIRS[k][1])), (0, 0))
        elif kind == "held":
            face = next((DIRS[k] for k in reversed(down) if DIRS[k] in (face, (-face[0], -face[1]))), face)
        elif due != face and due != (0, 0) and ((on and open_(tx + due[0], ty + due[1])) or (not on and due == (-face[0], -face[1]))):
            face = due
        if on and not open_(tx + face[0], ty + face[1]):
            face = (0, 0)
        me = [me[0] + face[0], me[1] + face[1]]
        dots.discard(((me[0] + SUB // 2) // SUB, (me[1] + SUB // 2) // SUB))
        for f in foes:
            if tick % 5 < pace:
                if f[0] % SUB == 0 and f[1] % SUB == 0:
                    a, b = f[0] // SUB, f[1] // SUB
                    ways = [d for d in DIRS.values() if open_(a + d[0], b + d[1])]
                    ways = [d for d in ways if d != (-f[2][0], -f[2][1])] or ways
                    f[2] = (min(ways, key=lambda d: abs((a + d[0]) * SUB - me[0]) + abs((b + d[1]) * SUB - me[1]))
                            if rng.random() < hunt else rng.choice(ways))
                f[0], f[1] = f[0] + f[2][0], f[1] + f[2][1]
            if abs(f[0] - me[0]) + abs(f[1] - me[1]) < 0.8 * SUB:
                return total - len(dots), total, tick / 30.0, max(ms), sum(ms) / len(ms)
        tick += 1
    return total - len(dots), total, cap if dots else tick / 30.0, max(ms), sum(ms) / len(ms)


def job(a):
    return a, play(*a)


if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    with ProcessPoolExecutor(10) as ex:
        res = list(ex.map(job, [(k, i) for k in KINDS for i in range(many)], chunksize=2))
    for k in KINDS:
        v = np.array([o for (kk, _), o in res if kk == k], float)
        print(f"{k:7} dots {100 * (v[:, 0] / v[:, 1]).mean():5.1f}%  alive {v[:, 2].mean():5.1f} s of 40  "
              f"cleared {100 * (v[:, 0] == v[:, 1]).mean():3.0f}%  step {v[:, 4].mean():4.1f} ms, worst {v[:, 3].max():4.0f}")
