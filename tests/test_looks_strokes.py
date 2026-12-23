"""Unbroken mouse strokes (kaggle/strokes.py, build 23) in a built notebook; fails on builds without them.

    python tests/test_looks_strokes.py <notebook.ipynb> <folder with the gga package>
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_looks_controllers import LOADER  # noqa: E402


def presses(ns, act):
    """What the page would see: the points of each press of the left button."""
    from gga.protocol import MAX_STEPS
    c = ns["Compiler"](1600, 1000, ns["ToolTable"]([]), None)
    ops = ns["parse_program"]("ACT: " + act)
    assert ns["parse_program"]("ACT: " + ns["fmt_program"](ops)) == ops, act          # the log shows what was played
    a = (c.single(ops[0]) if len(ops) == 1 else None) or c.sequence(ops)
    if a.tool == "drag":
        p = a.params
        return [[(p["x1"], p["y1"]), (p["x2"], p["y2"])]]
    steps, out, down = a.params["steps"], [], False
    assert len(steps) <= MAX_STEPS and not steps[-1]["buttons"]
    for s in steps:
        if s["buttons"]:
            out += [] if down else [[]]
            out[-1].append((s["x"], s["y"]))
        down = bool(s["buttons"])
    return out


def test_strokes(ns):
    px = lambda x, y: ns["Compiler"](1600, 1000, ns["ToolTable"]([]), None).pix((x, y))
    corners = [px(600, 700), px(700, 900), px(800, 700)]
    for act in ("drag 600 700 700 900; drag 700 900 800 700", "drag 600 700 700 900 800 700"):    # the coach's own words in lab 28
        got = presses(ns, act)
        assert len(got) == 1, f"{act}: the button was pressed {len(got)} times"
        assert [p for p in got[0] if p in corners][0] == corners[0] and got[0][-1] == corners[2] and corners[1] in got[0]
    circle = "drag " + " ".join(f"{700 + dx} {800 + dy}" for dx, dy in
                                ((0, -90), (60, -60), (90, 0), (60, 60), (0, 90), (-60, 60), (-90, 0), (-60, -60), (0, -90)))
    assert len(presses(ns, circle)) == 1
    assert len(presses(ns, "drag 100 100 200 200; drag 200 200 300 100; drag 300 100 100 100")) == 1     # a closed triangle


def test_other_drags(ns):
    assert len(presses(ns, "drag 100 100 200 200; drag 300 300 400 400")) == 2                # not joined
    assert len(presses(ns, "drag 100 100 200 200; drag 200 200 100 100")) == 2                # there and back
    assert len(presses(ns, "drag 100 100 200 200; click 200 200; drag 200 200 300 100")) == 3
    assert len(presses(ns, "drag 100 100 200 200 300")) == 1                                  # an odd number too many
    assert presses(ns, "drag 100 100 200 200")[0][-1] == presses(ns, "drag 100 100 200 200; wait 50")[0][-1]
    ops = ns["parse_program"]("ACT: drag 100 100 200 200; wait 50")
    assert ops[0] == {"op": "drag", "xy": (100, 100), "xy2": (200, 200)}                      # a plain drag is what it was


if __name__ == "__main__":
    os.environ["NB"] = sys.argv[1]
    sys.path.insert(0, sys.argv[2])
    ns = {"__name__": "nbagent"}
    exec(compile(LOADER, "nbagent", "exec"), ns)
    test_other_drags(ns)
    test_strokes(ns)
    print("strokes: ok")
