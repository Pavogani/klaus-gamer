"""The speed edits in kaggle/looks_edits.py must not change what the agent sees.

Runs detection and tracking from the original notebook and from the patched build on the same moving scenes and
compares every blob and every track. The notebooks are not in this repository:

    python tests/test_looks_speed.py <original.ipynb> <patched.ipynb>
"""
import ast
import json
import random
import sys

import numpy as np

SKIP = {"Controller", "QwenAgent", "BackgroundCoach"}


def load(path):
    """One namespace per copy of the controller code (the agent's and the lab worker's)."""
    out = []
    for cell in json.load(open(path, encoding="utf-8"))["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] != "code" or "class CtlTracker" not in src:
            continue
        keep = []
        for node in ast.parse("\n".join("" if l[:1] in "%!" else l for l in src.split("\n"))).body:
            name = getattr(node, "name", "")
            if name in SKIP:
                continue
            simple = isinstance(node, ast.Assign) and not any(isinstance(k, ast.Call) and not isinstance(k.func, ast.Name)
                                                              for k in ast.walk(node))
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)) or simple:
                keep.append(node)
        ns = {"__name__": "looks"}
        for node in keep:
            try:
                exec(compile(ast.Module([node], []), path, "exec"), ns)
            except Exception:
                pass                                           # not needed by detection or tracking
        out.append(ns)
    return out


def scenes(seed, steps=40, h=144, w=256):
    rng = random.Random(seed)
    bg = np.array([rng.randrange(256) for _ in range(3)])
    noise = np.random.default_rng(seed)
    base = np.clip(bg + noise.integers(-6, 7, (h, w * 2, 3)), 0, 255)
    for _ in range(12):
        x, y = rng.randrange(w * 2 - 30), rng.randrange(h - 30)
        base[y:y + rng.randrange(4, 28), x:x + rng.randrange(4, 28)] = [rng.randrange(256) for _ in range(3)]
    things = [[rng.uniform(0, w), rng.uniform(0, h), rng.uniform(-6, 6), rng.uniform(-6, 6), rng.randrange(2, 14),
               [rng.randrange(256) for _ in range(3)]] for _ in range(rng.randrange(1, 30))]
    scroll = rng.choice((0, 0, 3))
    for i in range(steps):
        v = base[:, (i * scroll) % w:][:, :w].copy()
        for k in things:
            k[0], k[1] = (k[0] + k[2]) % w, (k[1] + k[3]) % h
            v[int(k[1]):int(k[1]) + k[4], int(k[0]):int(k[0]) + k[4]] = k[5]
        yield v.astype(np.int16), rng.choice((None, "d", "a", "w+d", "tap Space"))


def tracks(tr):
    return [(k["x"], k["y"], k["n"], tuple(k["rgb"]), k["seen"], repr(list(k["hist"]))) for k in tr.tracks]


def blobs(found):
    return [tuple(getattr(b, k) for k in ("x", "y", "w", "h", "n", "rgb", "static")) for b in found]


def main(old, new):
    old, new = load(old), load(new)
    assert len(old) == len(new) == 2, (len(old), len(new))
    seen = matched = 0
    for a, b in zip(old, new):
        for seed in range(30):
            ta, tb = a["CtlTracker"](), b["CtlTracker"]()
            for i, (v, cmd) in enumerate(scenes(seed)):
                mask = np.abs(v - v[0, 0]).max(-1) > 30
                still = np.random.default_rng(i).random(mask.shape) < 0.93
                x, y = (blobs(n["ctl_blobs"](mask, img=v, static=still)) for n in (a, b))
                assert x == y, f"blobs differ: seed {seed}, step {i}"
                ta.update(v, i * 0.2, cmd)
                tb.update(v, i * 0.2, cmd)
                assert tracks(ta) == tracks(tb), f"tracks differ: seed {seed}, step {i}"
                seen, matched = seen + len(x), matched + sum(len(k["hist"]) > 1 for k in ta.tracks)
    assert seen > 1000 and matched > 1000, (seen, matched)
    print(f"same results: {seen} blobs, {matched} tracks followed over time")


if __name__ == "__main__":
    main(*sys.argv[1:3])
