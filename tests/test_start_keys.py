"""Start and pause keys: which ones the controls text names, and how often they get through (kaggle/startkeys.py).

    python -m unittest tests.test_start_keys
"""
import re
import unittest
from pathlib import Path

NAMED = {k.lower(): k for k in ("Enter", "Space", "Escape", "Shift", "Control")}
NS = {"re": re, "norm_key": lambda t: NAMED.get(t.lower()) or (t.lower() if len(t) == 1 else None)}
_src = (Path(__file__).parent.parent / "kaggle/startkeys.py").read_text(encoding="utf-8")
exec(_src[:_src.index("_sk_send0")], NS)
read, Guard = NS["sk_read"], NS["KeyGuard"]
TAP = lambda k: [{"op": "tap", "key": k, "n": 1}]


def pressed(guard, key, times, still):
    return [t for t in times if guard.clean(TAP(key), t, still(t))]


class StartKeys(unittest.TestCase):
    def test_read(self):
        for text, want in {
            "Press N to start a new game. Arrow keys steer.": ({"n"}, set()),
            "Press Space to start, to fire and to play again. Left and right arrows move.": (set(), set()),
            "Click the start button or press Enter. WASD moves, arrow keys shoot, P pauses.": ({"Enter"}, {"p"}),
            "WASD moves, K jumps and confirms, hold L to aim, Enter pauses.": (set(), {"Enter"}),
            "Press 1 to start a one-player game. Q moves your paddle up and A moves it down.": ({"1"}, set()),
            "Press R to restart. Press Space to jump.": ({"r"}, set()),
            "Press S to start. WASD moves.": (set(), set()),
            "A click starts the game. Move with the mouse.": (set(), set()),
            "": (set(), set()),
        }.items():
            self.assertEqual(read(text), want, text)

    def test_spam_does_not_restart(self):
        steps = [i * 0.2 for i in range(1200)]                       # tapped at every step for four minutes, picture moving
        got = pressed(Guard("Press N to start."), "n", steps, lambda t: 0.0)
        self.assertEqual(got[0], 0.0)
        self.assertLess(len(got), 10)
        self.assertGreater(min(b - a for a, b in zip(got, got[1:])), 5.9)

    def test_new_round_is_not_delayed(self):
        g = Guard("Press N to start.")
        self.assertEqual(pressed(g, "n", [0.0, 60.0, 130.0], lambda t: 0.0), [0.0, 60.0, 130.0])
        self.assertLess(pressed(g, "n", [200 + i * 0.2 for i in range(30)], lambda t: 9.0)[1], 203.5)   # a still menu: soon again

    def test_pause(self):
        g = Guard("P pauses. WASD moves.")
        steps = [i * 0.2 for i in range(300)]
        got = pressed(g, "p", steps, lambda t: 0.0)
        self.assertEqual(got[0], 0.0)                                # a menu that moves may need this key to start
        self.assertLess(len(got), 4)                                 # asked for at every step of a minute
        g = Guard("P pauses. WASD moves.")
        self.assertEqual(len(pressed(g, "p", [0.0, 0.2], lambda t: 5.0)), 1)
        self.assertTrue(g.clean(TAP("p"), 2.2, 2.0))                 # it did pause: out again after two seconds

    def test_the_rest_is_kept(self):
        g = Guard("Press N to start.")
        prog = TAP("n") + [{"op": "hold", "keys": ["ArrowLeft"], "buttons": [], "xy": None, "ms": 200}]
        self.assertEqual(g.clean(prog, 0.0, 0.0), prog)
        self.assertEqual(g.clean(prog, 0.2, 0.0), prog[1:])
        both = [{"op": "hold", "keys": ["n", "ArrowLeft"], "buttons": [], "xy": None, "ms": 200}]
        self.assertEqual(g.clean(both, 0.4, 0.0), prog[1:])
        self.assertEqual(g.clean(TAP("Space"), 0.6, 0.0), TAP("Space"))


if __name__ == "__main__":
    unittest.main()
