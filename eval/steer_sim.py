"""Offline test of the steering skill (s.steer) against the usual hand-written rules.

    python eval/steer_sim.py

An arena on the 0-1000 grid: collect items, do not touch enemies. A command takes effect 0.2 s after the look, now
and then 0.4 s (a late decision), and positions are seen with a little noise. KINDS: chase = enemies that home in,
rain = things falling through, mix = both with bouncing ones.
"""
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flap_sim import NS  # noqa: E402  (the skills, bound to a minimal state)

KINDS = {"chase": (3, 0, 0), "rain": (0, 9, 0), "mix": (2, 4, 4)}
SPEED = 320.0


class State(NS["State"]):
    @staticmethod
    def _xy(p):
        return (p.x, p.y) if hasattr(p, "x") else (p[0], p[1])


def blob(x, y, r):
    return NS["Blob"](int(x), int(y), int(2 * r), int(2 * r))


def plain_goal(s, p, goal, foes):
    """Go to the item; nothing else."""
    return "+".join(k for k in (("w" if goal[1] < p.y - 12 else "s" if goal[1] > p.y + 12 else ""),
                                ("a" if goal[0] < p.x - 12 else "d" if goal[0] > p.x + 12 else "")) if k)


def plain_away(s, p, goal, foes):
    """What the coach usually writes: run from the nearest enemy when it is close, else go to the item."""
    f = min(foes, key=lambda f: math.hypot(f.x - p.x, f.y - p.y), default=None)
    if f and math.hypot(f.x - p.x, f.y - p.y) < 180:
        return ("w" if f.y > p.y else "s") + "+" + ("a" if f.x > p.x else "d")
    return plain_goal(s, p, goal, foes)


def skill(s, p, goal, foes):
    return s.steer(p, goal, foes, keys="wasd")


RULES = {"goal": plain_goal, "away": plain_away, "steer": skill}


def play(kind, rule, seed, cap=60.0, miss=0.07):
    rng = random.Random(seed)
    s = State()
    s.mem = {}
    x, y, cur, nxt = 500.0, 500.0, "", ("", 9e9)
    new_item = lambda: (rng.uniform(80, 920), rng.uniform(80, 920))
    item, got, t, look = new_item(), 0, 0.0, 0.0
    foes = []
    def spawn(k):
        if k == "chase":
            a = rng.uniform(0, 6.28)
            return [k, x + 480 * math.cos(a), y + 480 * math.sin(a), 0, 0, 18]
        if k == "rain":
            return [k, rng.uniform(0, 1000), rng.uniform(-600, -20), rng.uniform(-60, 60), rng.uniform(220, 420), 16]
        a = rng.uniform(0, 6.28)
        return [k, rng.choice((60, 940)), rng.uniform(60, 940), 260 * math.cos(a), 260 * math.sin(a), 20]
    for k, n in zip(("chase", "rain", "bounce"), KINDS[kind]):
        foes += [spawn(k) for _ in range(n)]
    dt = 0.02
    while t < cap:
        if t >= look:
            s.t = t
            seen = [blob(f[1] + rng.uniform(-3, 3), f[2] + rng.uniform(-3, 3), f[5]) for f in foes
                    if 0 <= f[1] <= 1000 and 0 <= f[2] <= 1000]
            cmd = RULES[rule](s, blob(x + rng.uniform(-3, 3), y + rng.uniform(-3, 3), 16), item, seen)
            look += 0.4 if rng.random() < miss else 0.2
            nxt = (cmd, look)
        if t + dt >= nxt[1]:
            cur, nxt = nxt[0], ("", 9e9)
        ks = cur.split("+")
        dx, dy = ("d" in ks) - ("a" in ks), ("s" in ks) - ("w" in ks)
        n = math.hypot(dx, dy) or 1.0
        x, y = min(985, max(15, x + dx / n * SPEED * dt)), min(985, max(15, y + dy / n * SPEED * dt))
        for i, f in enumerate(foes):
            if f[0] == "chase":
                d = math.hypot(x - f[1], y - f[2]) or 1.0
                f[1], f[2] = f[1] + (x - f[1]) / d * 190 * dt, f[2] + (y - f[2]) / d * 190 * dt
            else:
                f[1], f[2] = f[1] + f[3] * dt, f[2] + f[4] * dt
                if f[0] == "bounce":
                    f[3], f[4] = (-f[3] if not 20 < f[1] < 980 else f[3]), (-f[4] if not 20 < f[2] < 980 else f[4])
                    f[1], f[2] = min(980, max(20, f[1])), min(980, max(20, f[2]))
                elif f[2] > 1020:
                    foes[i] = spawn("rain")
            if t > 1.0 and math.hypot(x - f[1], y - f[2]) < f[5] + 14:
                return got, t
        if math.hypot(x - item[0], y - item[1]) < 36:
            got, item = got + 1, new_item()
        t += dt
    return got, t


def job(a):
    return a, play(*a)


if __name__ == "__main__":
    todo = [(k, r, i) for k in KINDS for r in RULES for i in range(48)]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(job, todo, chunksize=6))
    for k in KINDS:
        for r in RULES:
            v = [o for (kk, rr, _), o in res if (kk, rr) == (k, r)]
            print(f"{k:6} {r:6} items {np.mean([o[0] for o in v]):5.1f}  survived {np.mean([o[1] for o in v]):5.1f} s of 60")
