"""Controller checks and the fire-key re-press in a built looks notebook (needs the unpacked competition package).

    python tests/test_looks_controllers.py <notebook.ipynb> <folder with the gga package>
"""
import os
import sys

LOADER = r'''
import json, os, sys, time, tempfile, types, importlib, socket
from pathlib import Path
NB = Path(os.environ["NB"]); W = Path(tempfile.mkdtemp(prefix="nbw")).as_posix()
g = globals()
import contextlib, io, random, subprocess, threading, warnings, signal, shlex
import numpy as np
RERUN, FULL_COMMIT, NOTEBOOK_START_TIME = True, False, time.time()
SERVED_MODEL_NAME, SERVED_MODEL_PORT, FLASH_URL = "flashnext", 8001, "http://127.0.0.1:9"
FLASH_ARGS = FLASH_PROC = None
def _flash_healthy(t=2.0): return False
def show_log_tail(*a): pass
def launch_flash(): raise RuntimeError
for c in json.loads(NB.read_text(encoding="utf-8"))["cells"]:
    s = "".join(c["source"]).replace("/kaggle/working", W)
    if c["cell_type"] != "code" or "import sglang, torch" in s or "def _find_dir" in s or "GGAInferenceServer().run()" in s: continue
    if s.startswith("%%writefile"):
        head, body = s.split("\n", 1); p = Path(head.split()[1]); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(body, encoding="utf-8"); continue
    if W not in sys.path: sys.path[:0] = [W, W + "/o1"]
    sys.path_importer_cache.clear(); importlib.invalidate_caches()
    exec(compile(s, "cell", "exec"), g)
'''


def test_controllers(ns):
    ok = lambda code: ns["ctl_compile"](code)
    run = lambda code: ns["_limited"](ok(code)[0], (None,))
    assert run("def control(s):\n    i = 0\n    while i < 7:\n        i += 1\n        if i == 3: continue\n        if i == 5: break\n    return str(i)") == "5"
    assert run("def control(s):\n    n = 0\n    while True:\n        n += 1\n    return 'x'") == "x"          # ends by itself
    assert run("def control(s):\n    n = 0\n    while True:\n        try:\n            n += 1\n        except:\n            pass\n    return str(n)") == "400"
    assert run("def control(s):\n    open = 3\n    return str(open)") == "3"
    assert run("def control(s):\n    return 'a' if type((1, 2)) is tuple else 'b'") == "a"
    for bad in ("def control(s):\n    return open('x')", "def control(s):\n    return eval('1')", "import os\ndef control(s):\n    return ''",
                "def control(s):\n    return s.__class__", "def control(s):\n    return type(s).__subclasses__()", "def control(s):\n    return dir(s)"):
        assert ok(bad)[0] is None, bad
    fn, why = ok("def control(s):\n    f = open\n    open = 1\n    return str(f)")                     # own name, read too early
    try:
        assert fn is None or not ns["_limited"](fn, (None,))
    except NameError:
        pass
    fn, _ = ok("open = open\ndef control(s):\n    return 'x'")
    assert fn is None


def test_repress(ns):
    class A:
        _repress = ns["_repress"]
    a, p, f = A(), ns["parse_program"], ns["fmt_program"]
    sent = [f(a._repress(p("hold Space+ArrowLeft" if i % 2 else "hold Space+ArrowRight"), i * 0.2)) for i in range(30)]
    text = [x if isinstance(x, str) else "; ".join(x) for x in sent]
    gaps = [i for i, x in enumerate(text) if " 50" in x]
    assert gaps == [13, 26], gaps
    assert text[13].replace(" ", "").startswith("holdArrowLeft50;holdSpace+ArrowLeft"), text[13]
    assert all(" 50" not in f(a._repress(p("hold ArrowLeft"), 10 + i * 0.2)) for i in range(40))            # steering keys stay down
    a = A()
    assert all(" 50" not in str(f(a._repress(p("tap Space"), i * 0.2))) for i in range(40))
    a = A()
    assert "wait 50" in [f(a._repress(p("hold Mouse 500 400"), i * 0.2)) for i in range(20)][13]


def opening(ns, controls, ready, seconds=8.0):
    """What the agent sends at a start screen that stands still: [(time, 'model' or the start step's input)]."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (640, 480), (20, 30, 60))
    draw = ImageDraw.Draw(im)
    for y in range(80, 400, 60):
        draw.rectangle((160, y, 480, y + 24), fill=(220, 200, 90))
    buf = ns["io"].BytesIO()
    im.save(buf, "JPEG")
    ns["MANAGER"].ready = lambda: ready
    agent, out, k = ns["Agent"]().fallback, [], 1
    agent.gemma.step = lambda obs, tools: ns["Action"]("model")
    agent.gemma.last_action = "model"
    while 0.2 * k < seconds:
        obs = ns["types"].SimpleNamespace(image=buf.getvalue(), elapsed_s=round(0.2 * k, 1), last_action={"ok": True}, frames=[],
                                          info={"controls": controls, "description": "x", "width": 640, "height": 480})
        a = agent.step(obs, [])
        out.append((obs.elapsed_s, "model" if a.tool == "model" else "skip" if a.tool == "skip" else agent.previous))
        k += 1
    return out


def test_opening(ns):
    first = lambda run, what: next((t for t, x in run if x.startswith(what)), 99.0)
    for ready in (True, False):
        run = opening(ns, "Press Space to start. Arrow keys move.", ready)
        assert first(run, "tap Space") < 1.0, run              # a start key is pressed as early as ever
        run = opening(ns, "Press N to start a new game. Arrow keys steer.", ready)
        assert first(run, "tap n") < 1.0, run
        run = opening(ns, "WASD moves, K jumps and confirms, press L again to warp, Enter pauses.", ready)
        assert first(run, "tap Enter") == 99.0, run            # the pause key never
    run = opening(ns, "Click Play. WASD moves, hold the left button to fire.", True)
    assert first(run, "model") < 0.5, run                      # the model sees the button: its turn at once
    assert 2.9 < first(run, "click") < 5.0, run                # still a start screen after three seconds: the sweep helps
    run = opening(ns, "Click Play. WASD moves, hold the left button to fire.", False)
    assert first(run, "click") < 1.0, run                      # no model yet: the sweep is all there is


if __name__ == "__main__":
    os.environ["NB"] = sys.argv[1]
    sys.path.insert(0, sys.argv[2])
    ns = {"__name__": "nbagent"}
    exec(compile(LOADER, "nbagent", "exec"), ns)
    ns["_repress"] = next(k._repress for k in ns["QwenAgent"].__mro__ if "_repress" in vars(k))
    test_controllers(ns)
    test_repress(ns)
    test_opening(ns)
    print("controllers, re-press and opening: ok")
