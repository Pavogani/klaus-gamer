"""Offline flights for the flap skill: same physics and timing as the browser games, hundreds of flights in seconds.

    python eval/flap_sim.py            # mean pipes per flight (cap 40) for each kind of flyer
"""
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

MS = []
SRC = (Path(__file__).resolve().parent.parent / "kaggle" / "skills.py").read_text(encoding="utf-8")


class Blob:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.x0, self.y0 = x - w // 2, y - h // 2


NS = {"_math": math, "_np": np, "Blob": Blob, "_clamp": lambda v, a, b: max(a, min(b, v))}
exec("class State:\n    def __init__(s): s.mem, s.t = {}, 0.0\n" + SRC, NS)

# grid units (1000 = screen height) and seconds; bx = player x, sp = wall speed, w = wall width, r = half size
KINDS = {
    "flya": dict(up=620, g=1900, sp=220, gap=270, w=70, every=1.7, lo=200, span=450, bx=280, r=28, floor=900),
    "flyb": dict(up=500, g=1300, sp=300, gap=240, w=50, every=1.3, lo=200, span=480, bx=200, r=22, floor=960),
    "floppy": dict(up=276, g=900, sp=84, gap=90, w=32, every=1.4, lo=450, span=170, bx=47, r=12, floor=800),
}


def flight(k, seed, noise=3.0, state=None, cap=40, miss=0.07):
    rng, s = random.Random(seed), state or NS["State"]()
    for _ in range(9 if s.t else 0):                           # after a crash the player lies on the floor
        s._openings = lambda *a: []
        s.fly(Blob(k["bx"], k["floor"] - k["r"], int(1.6 * k["r"]), 2 * k["r"]), None)
        s.t += 0.2
    s.t += 1.5
    y, v, walls, due, passed, taps = 480.0, -k["up"], [], 1.2, 0, []
    t0 = t = s.t
    look = t
    while passed < cap:
        if t >= look - 1e-9:                                   # observation; the answer starts one step (0.2 s) later
            s.t = look
            p = Blob(k["bx"], int(round(y + rng.gauss(0, noise))), int(2 * k["r"] * .8), 2 * k["r"])
            ahead = [(w[0], w[0] + k["w"], w[1], w[1] + k["gap"]) for w in walls if w[0] + k["w"] > p.x0 and w[0] < 1000]
            s._openings = lambda *a: ahead
            t1 = time.perf_counter()
            cmd = s.fly(p, None)
            MS.append((time.perf_counter() - t1) * 1000)
            look += 0.4 if rng.random() < miss else 0.2        # now and then a decision comes one step late
            begin, at = look, 0.0
            taps = [k for k in taps if k < begin]              # the new program replaces the rest of the last one
            for op in cmd.split("; "):
                if op.startswith("wait"):
                    at += int(op.split()[1]) / 1000
                else:
                    taps.append(begin + at + rng.uniform(0, 0.03))
                    at += 0.11
        dt = 1 / 120
        if taps and t >= taps[0]:
            taps.pop(0)
            v = -k["up"]
        v += k["g"] * dt
        y += v * dt
        t += dt
        due -= dt
        if due <= 0:
            walls.append([1050.0, k["lo"] + rng.random() * k["span"], False])
            due = k["every"]
        for w in walls:
            w[0] -= k["sp"] * dt
            if not w[2] and w[0] + k["w"] < k["bx"]:
                w[2] = True
                passed += 1
            r = k["r"]
            if w[0] < k["bx"] + r * .6 and w[0] + k["w"] > k["bx"] - r * .6 and (y - r < w[1] or y + r > w[1] + k["gap"]):
                s.t = t + 1.5
                return passed, ("top" if y - r < w[1] else "bottom"), t - t0
        if y > k["floor"] - k["r"] or y < 0:
            s.t = t + 1.5
            return passed, "floor/sky", t - t0
    s.t = t + 1.5
    return passed, "cap", t - t0


if __name__ == "__main__":
    from collections import Counter
    for name, k in KINDS.items():
        got, why = [], Counter()
        for series in range(20):                               # as in a game: physics learned in one flight stays known
            st = NS["State"]()
            for i in range(5):
                n, w, _ = flight(k, series * 100 + i, state=st)
                got.append(n)
                why[w] += 1
        q = st.mem["_fl"]
        print(f"{name:7s} mean {np.mean(got):5.1f}  median {np.median(got):4.0f}  best {max(got)}  {dict(why)}  "
              f"learned g {q['g']:.0f}/{k['g']} up {q['up']:.0f}/{k['up']} speed {q['sp']:.0f}/{k['sp']}  {np.median(MS):.0f} ms")
