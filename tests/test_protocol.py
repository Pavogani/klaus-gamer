"""Action-format checks: every macro must produce inputs the harness accepts.

Run: python -m unittest discover -s tests
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from klaus_gamer.controls import Controls  # noqa: E402
from klaus_gamer.macros import MACROS, Ctx, menu_poke  # noqa: E402
from klaus_gamer.perception import Percept, decode, small_rgb  # noqa: E402
from sim.inputs import InputExecutor  # noqa: E402
from sim.play import jpeg  # noqa: E402
from sim.protocol import Action  # noqa: E402

W, H = 640, 480


def ctx(seed=0):
    c = Controls(move={"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown"},
                 jump="Space", fire="z", mouse=True, extra=["1", "2"], aim=True, mouse_fire=True, accel="ArrowUp",
                 shoot={"left": "j", "right": "l", "up": "i", "down": "k"})
    p = Percept(width=W, height=H,
                motion_blobs=[(0.0, 0.0, 1.0), (320.0, 250.0, 0.9), (W, H, 0.8)],
                outliers=[(W, H, 0.9), (100.0, 420.0, 0.5)])
    return Ctx(c, p, random.Random(seed), {}, W, H)


def seq(*steps):
    return Action("sequence", {"steps": list(steps)})


class MacroFormat(unittest.TestCase):
    def test_every_macro_is_accepted_and_ends_released(self):
        for name, fn in [(n, m.fn) for n, m in MACROS.items()] + [("menu_poke", menu_poke)]:
            for seed in range(5):
                ex = InputExecutor(W, H)
                status = ex.apply(fn(ctx(seed)), 0)
                self.assertTrue(status["ok"], f"{name}: {status}")
                fi = [ex.tick(f) for f in range(100)][-1]
                self.assertFalse(fi.keys_down or fi.mouse_down, f"{name} leaves inputs down")


class Executor(unittest.TestCase):
    def test_tool_style_steps_are_refused(self):
        ex = InputExecutor(W, H)
        old = {"tool": "press_key", "params": {"key": "Space"}, "delay_ms": 0}
        self.assertFalse(ex.apply(seq(old), 0)["ok"])

    def test_last_step_holds_until_next_action(self):
        ex = InputExecutor(W, H)
        ex.apply(seq({"keys": [], "duration_ms": 50}, {"keys": ["a"], "duration_ms": 0}), 0)
        down = ["a" in ex.tick(f).keys_down for f in range(10)]
        self.assertEqual(down, [False] + [True] * 9)
        ex.apply(Action("skip"), 10)
        self.assertIn("a", ex.tick(10).keys_down)
        ex.apply(Action("wait", {"duration_ms": 1, "release_inputs": True}), 11)
        self.assertFalse(ex.tick(11).keys_down)

    def test_button_edge_is_one_click(self):
        ex = InputExecutor(W, H)
        ex.apply(seq({"buttons": ["left"], "x": 5, "y": 6, "duration_ms": 150},
                     {"buttons": [], "duration_ms": 0}), 0)
        clicks = [c for f in range(6) for c in ex.tick(f).clicks]
        self.assertEqual(clicks, [(5, 6)])


class Frames(unittest.TestCase):
    def test_decode_accepts_timed_frames(self):
        from PIL import Image
        j = jpeg(Image.new("RGB", (W, H), (200, 10, 10)))
        self.assertTrue((small_rgb(decode((1.25, j))) == small_rgb(decode(j))).all())


if __name__ == "__main__":
    unittest.main()
