"""What the agent reads out of a game's description and controls.

Run: python -m unittest discover -s tests
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from klaus_gamer.controls import parse_controls  # noqa: E402
from klaus_gamer.macros import MACROS, Ctx, menu_poke  # noqa: E402
from klaus_gamer.perception import Percept  # noqa: E402


class ControlsText(unittest.TestCase):
    def dirs(self, text):
        return set(parse_controls(text).move)

    def test_stray_direction_words_do_not_remove_arrow_keys(self):
        four = {"left", "right", "up", "down"}
        self.assertEqual(self.dirs("Use the arrow keys. Take the stairs down."), four)
        self.assertEqual(self.dirs("Use WASD or arrow keys to fly, hold the left mouse button to fire."), four)

    def test_named_arrows_are_the_only_ones(self):
        self.assertEqual(self.dirs("Left and right arrows move."), {"left", "right"})
        self.assertEqual(self.dirs("Left and right arrows turn, up thrusts."), {"left", "right", "up"})
        self.assertEqual(self.dirs("ArrowLeft / ArrowRight to change lane."), {"left", "right"})

    def test_start_keys_include_letters_and_digits(self):
        self.assertEqual(parse_controls("Press N to start a new game.").start, ["n"])
        self.assertEqual(parse_controls("Press 1, 2 or 3 to choose a hero.").start, ["1", "2", "3"])
        self.assertEqual(parse_controls("Drag left to start.").swipe_start, "left")

    def test_separate_move_and_shoot_keys(self):
        c = parse_controls("WASD moves, arrow keys shoot, P pauses.")
        self.assertEqual((c.move["up"], c.shoot["up"]), ("w", "ArrowUp"))
        self.assertNotIn("p", c.all_keys())
        self.assertTrue(MACROS["twin_stick"].usable(c))

    def test_text_unlocks_its_own_strategy(self):
        for text, name in (("The mouse aims, hold the left button to fire.", "aim_fire"),
                           ("Up arrow accelerates, left and right steer.", "drive"),
                           ("Press 1 to 4 to pick a tower, then click to place it.", "place")):
            self.assertTrue(MACROS[name].usable(parse_controls(text)), name)
            self.assertFalse(MACROS[name].usable(parse_controls("Arrow keys move.")), name)

    def test_pause_key_is_never_poked(self):
        c = parse_controls("WASD moves, K jumps, Enter pauses.")
        action = menu_poke(Ctx(c, Percept(), random.Random(0), {}, 640, 480))
        self.assertNotIn("Enter", [k for st in action.params.get("steps", []) for k in st["keys"]])

if __name__ == "__main__":
    unittest.main()