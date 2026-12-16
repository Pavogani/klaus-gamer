"""Start-screen checks on drawn menus: pick the right button, never loop between menus.

Run: python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from klaus_gamer.controls import Controls  # noqa: E402
from klaus_gamer.starter import Starter  # noqa: E402

W, H = 1600, 900


def menu(title, labels):
    im = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((W // 2, 130), title, fill=(90, 200, 230), anchor="mm", font_size=60)
    for i, label in enumerate(labels):
        y = 330 + i * 130
        d.rectangle((470, y - 48, 1130, y + 48), outline=(40, 50, 55), width=3)
        d.text((W // 2, y), label, fill=(90, 200, 230), anchor="mm", font_size=36)
    return im


def play(t):
    im = Image.new("RGB", (W, H), (20, 60, 20))
    d = ImageDraw.Draw(im)
    for i in range(6):
        x = int(t * 400 + i * 260) % W
        d.rectangle((x, 200 + i * 90, x + 60, 240 + i * 90), fill=(230, 120, 40))
    return im


class FakeGame:
    """Three screens; `play_label` is the button that really starts the game."""
    LABELS = {"home": ["PLAY", "SETTINGS", "CREDITS"], "settings": ["Volume: 3", "Music: 2", "OK"]}

    def __init__(self, play_label="PLAY", still=False):
        self.screen, self.play_label, self.still = "home", play_label, still

    def draw(self, t):
        if self.screen == "play" and self.still:       # a quiet game with labels on screen
            return menu("Energy: 20", ["Build", "Iron: 0"])
        return play(t) if self.screen == "play" else menu(self.screen, self.LABELS[self.screen])

    def apply(self, action):
        if self.screen == "play" or action is None or action.tool != "sequence":
            return
        for st in action.params["steps"]:
            if "left" in st["buttons"] and 470 <= st["x"] <= 1130:
                for i, label in enumerate(self.LABELS[self.screen]):
                    if abs(st["y"] - (330 + i * 130)) <= 48:
                        self.screen = ("play" if label == self.play_label else
                                       "settings" if label == "SETTINGS" else
                                       "home" if label == "OK" else self.screen)
                        return


def run(game, seconds, starter=None, t0=0.2):
    s = starter or Starter()
    started, t = None, t0
    while t < t0 + seconds:
        a = s.step(game.draw(t), t, Controls(mouse=True), "Click to aim", earlier=game.draw(t - 0.15))
        game.apply(a)
        if game.screen == "play" and started is None:
            started = t - t0
        t = round(t + 0.2, 1)
    return s, started


class StartScreens(unittest.TestCase):
    def test_top_button_first(self):
        _, started = run(FakeGame(), 5)
        self.assertIsNotNone(started)
        self.assertLess(started, 0.3)

    def test_wrong_menu_does_not_trap_it(self):
        _, started = run(FakeGame(play_label="CREDITS"), 20)
        self.assertIsNotNone(started)

    def test_replays_the_start_after_game_over(self):
        game = FakeGame()
        s, _ = run(game, 5)
        game.screen = "home"
        _, started = run(game, 2, starter=s, t0=60.0)
        self.assertIsNotNone(started)
        self.assertLess(started, 0.3)

    def test_a_still_game_is_not_mistaken_for_a_menu_for_good(self):
        game = FakeGame(still=True)
        s, _ = run(game, 30)
        game.screen = "home"
        _, started = run(game, 2, starter=s, t0=60.0)
        self.assertIsNotNone(started)
        self.assertLess(started, 0.3)

    def test_gets_out_of_settings(self):
        game = FakeGame()
        game.screen = "settings"
        _, started = run(game, 15)
        self.assertIsNotNone(started)

    def test_leaves_a_game_without_a_menu_alone(self):
        s, t = Starter(), 0.2
        while t < 5:
            self.assertIsNone(s.step(play(t), t, Controls(mouse=True), "Click to aim", earlier=play(t - 0.15)))
            t = round(t + 0.2, 1)


if __name__ == "__main__":
    unittest.main()
