"""Offline games for the paddle and jump skills: made-up pongs, breakouts and runners, drawn as pictures.

    python eval/play_sim.py <agent notebook> [games per kind]     # the notebook supplies ctl_blobs; skills come from kaggle/skills.py

Same timing as the real thing: a look every 0.2 s, the answer starts at the next look.
"""
import json
import math
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 320, 200                                                # the picture; the skills see a 0-999 grid


def state(nb):
    src = "\n".join("".join(c["source"]) for c in json.loads(Path(nb).read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code")
    blob = re.search(r"class Blob:.*?(?=\ndef ctl_view)", src, re.S).group(0)
    blobs = re.search(r"def ctl_blobs\(.*?(?=\n\ndef )", src, re.S).group(0)
    ns = {"_math": math, "_np": np, "_clamp": lambda v, a, b: max(a, min(b, v)), "CTL_CELL": int(re.search(r"CTL_CELL\s*=\s*(\d+)", src).group(1))}
    skills = Path(os.environ.get("SKILLS") or HERE.parent / "kaggle" / "skills.py").read_text(encoding="utf-8")
    exec(blob + "\n\n" + blobs + "\n\nclass State:\n    def __init__(s): s.mem, s.t, s._cur, s._prev = {}, 0.0, None, None\n" + skills, ns)
    return ns["State"]()


def plan(cmd, at):
    """[(from, to, keys)] of a command line that starts at time at."""
    out = []
    for op in filter(None, (k.strip() for k in cmd.split(";"))):
        k = op.split()
        ms = 110 if k[0] == "tap" else int(k[-1])
        if k[0] != "wait":
            out.append((at, at + ms / 1000, set(k[1].split("+"))))
        at += ms / 1000
    return out


def ball_game(nb, kind, seed, secs=60):
    """Share of the balls returned (pong against a wall, or breakout with bricks)."""
    rng, s = random.Random(seed), state(nb)
    up = kind.startswith("pong")
    keys = ("w", "s") if up else ("ArrowLeft", "ArrowRight")
    A, C = (H, W) if up else (W, H)                            # along and across the paddle, in pixels
    size, sp, v = rng.uniform(.11, .2) * A, rng.uniform(.4, .9) * A, rng.uniform(.3, .6) * C
    face = C * .06 if up else C * .93
    bg, fg = ((0, 0, 0), (255, 255, 255)) if rng.random() < .5 else ((20, 30, 70), (240, 180, 60))
    bricks = {(i, j) for i in range(10) for j in range(4)} if kind == "breakout" else set()
    p, a, c, va, vc = A / 2, A / 2, C / 2, v * rng.uniform(-.7, .7), v * (-1 if up else 1)
    hit = miss = 0
    todo, look, t, dt = [], 0.0, 0.0, 1 / 100
    while t < secs:
        if t >= look - 1e-9:
            f = np.zeros((A, C, 3) if not up else (H, W, 3), np.int16)
            f = np.zeros((H, W, 3), np.int16) + np.array(bg, np.int16)
            box = lambda a0, a1, c0, c1, col: f.__setitem__((slice(max(0, int(a0)), int(a1)), slice(max(0, int(c0)), int(c1))) if up else
                                                          (slice(max(0, int(c0)), int(c1)), slice(max(0, int(a0)), int(a1))), col)
            if kind == "pong2":                                # walls, a net, a panel of text lines
                f[:4] = f[-4:] = fg
                f[::10, W // 2:W // 2 + 2] = fg
                f[20:60:3, W - 30:W - 8] = (120, 120, 120)
            for i, j in bricks:
                box(i * A / 10 + 1, (i + 1) * A / 10 - 1, C * .1 + j * 9, C * .1 + j * 9 + 7, [(200, 60, 60), (60, 200, 60), (80, 80, 230), (200, 200, 60)][j])
            box(p - size / 2, p + size / 2, face - 2, face + 2, fg)
            box(a - 2, a + 3, c - 2, c + 3, fg)
            s._prev, s._cur, s.t = s._cur, f, round(look, 3)
            cmd = s.paddle(keys, "Space")
            look += .2
            todo = [k for k in todo if k[0] < look] + plan(cmd, look)
            todo = [(x, min(y, look) if x < look else y, k) for x, y, k in todo]
        on = set().union(*[k for x, y, k in todo if x <= t < y] or [set()])
        p = min(A - size / 2, max(size / 2, p + sp * dt * ((keys[1] in on) - (keys[0] in on))))
        a, c, t = a + va * dt, c + vc * dt, t + dt
        m = 4 if kind == "pong2" else 0
        if a < m + 2 or a > A - m - 2:
            va = abs(va) if a < A / 2 else -abs(va)
        far = c > C - 3 if up else c < 3
        if far:
            vc = -vc
            c += 2 * vc * dt
            va = v * rng.uniform(-.8, .8)
        b = (int(a * 10 / A), int((c - C * .1) // 9))
        if b in bricks and c > C * .1:
            bricks.discard(b)
            vc = -vc
        if (c < face + 3 and vc < 0) if up else (c > face - 3 and vc > 0):
            if abs(a - p) < size / 2 + 3:
                hit += 1
                vc = -vc
                va = max(-v, min(v, va + (a - p) / size * v * .8))
            else:
                miss += 1
                a, c, va, vc = A / 2, C / 2, v * rng.uniform(-.7, .7), v * (-1 if up else 1)
    return hit / max(1, hit + miss)


def runner(nb, kind, seed, secs=60):
    """Seconds per crash (cap 60) of an endless runner."""
    rng, s = random.Random(seed), state(nb)
    fast = {"slow": .35, "mid": .6, "fast": .85, "lost": .6}[kind] * W
    T, top = rng.uniform(.5, .85), rng.uniform(.28, .42) * H   # air time and height of a full jump
    w, h, x, floor = rng.randint(12, 22), rng.randint(20, 34), rng.randint(15, 60), int(H * .8)
    dark = rng.random() < .5
    bg, fg = ((250, 250, 250), (80, 80, 80)) if dark else ((30, 40, 80), (240, 200, 90))
    obs, due, air, t, look, todo, crash, dt, still = [], 1.5, None, 0.0, 0.0, [], 0, 1 / 100, 0.0
    while t < secs:
        y = 0.0 if air is None else max(0.0, 4 * top * (air / T) * (1 - air / T))
        if t >= look - 1e-9:
            f = np.zeros((H, W, 3), np.int16) + np.array(bg, np.int16)
            f[floor:floor + 2] = fg
            for i in range(0, W, 23):                          # pebbles
                f[floor + 5, int(i - t * fast) % W] = fg
            for x0, ww, hh in obs:
                f[floor - hh:floor, max(0, int(x0)):max(0, int(x0 + ww))] = fg
            y0 = int(floor - y - h)
            f[max(0, y0):max(0, y0 + h), x:x + w] = fg
            s._prev, s._cur, s.t = s._cur, f, round(look, 3)
            up = 300 if kind == "lost" else 0                  # a box measured on the start screen, where the runner stood higher
            cmd = s.jump((x * 1000 / W, (floor - h) * 1000 / H - up, (x + w) * 1000 / W, floor * 1000 / H - up), "Space")
            look += .2
            todo = [(p, min(q, look), k) for p, q, k in todo if p < look] + plan(cmd, look)
        t += dt
        on = any(p <= t < q for p, q, _k in todo)
        if still > 0:                                          # game over screen: a key starts anew
            still -= dt
            if on and still < 1.5:
                still, obs, due, air = 0.0, [], 1.5, None
            elif still <= 0:
                still = 1.0
            continue
        if on and air is None:
            air = 0.0
        elif air is not None:
            air += dt
            air = None if air >= T else air
        due -= dt
        if due <= 0:
            obs.append([W, rng.randint(6, 20), rng.randint(int(.4 * h), int(min(h, .6 * top)))])
            due = T + rng.uniform(.45, 1.6)
        for o in obs:
            o[0] -= fast * dt
            if o[0] < x + w - 2 and o[0] + o[1] > x + 2 and y < o[2] - 1:
                crash, still = crash + 1, 2.0
        obs = [o for o in obs if o[0] + o[1] > -5]
    return secs / (crash + 1)


KINDS = {"pong": ball_game, "pong2": ball_game, "breakout": ball_game, "slow": runner, "mid": runner, "fast": runner, "lost": runner}


def one(a):
    return KINDS[a[1]](*a)


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    with ProcessPoolExecutor(10) as ex:
        jobs = [(sys.argv[1], k, i) for k in KINDS for i in range(n)]
        got = list(ex.map(one, jobs))
    for k, f in KINDS.items():
        v = [g for g, j in zip(got, jobs) if j[1] == k]
        print(f"{k:9s} {'balls returned' if f is ball_game else 'seconds per crash (cap 60)'}: mean {np.mean(v):.2f}  worst {min(v):.2f}  best {max(v):.2f}")
