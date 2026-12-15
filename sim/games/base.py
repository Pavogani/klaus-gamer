"""Base class for the stand-in games.

Each game runs on a fixed 20 Hz tick, draws itself with Pillow, and keeps a
progress value (its own score). When an episode ends the game shows GAME OVER for
1.5 seconds and restarts with the score reset; the runner keeps the best value,
like the competition's "best score so far".

Each game also has an `oracle` policy that reads the game state directly. Its score
stands in for the human baseline when calibrating (see eval/calibrate.py).
"""
from __future__ import annotations

import random

from PIL import Image, ImageDraw, ImageFont

from ..inputs import FrameInput
from ..protocol import Action

W, H = 640, 480
RESTART_FRAMES = 30

try:
    _FONT = ImageFont.load_default(size=22)
    _BIG = ImageFont.load_default(size=48)
except TypeError:  # Pillow < 10.1
    _FONT = _BIG = ImageFont.load_default()


class Game:
    game_id = "base"
    title = "Base"
    genre = "other"
    description = ""
    controls = ""
    bg = (20, 20, 30)

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.width, self.height = W, H
        self.frame = 0
        self.value = 0.0
        self.over = False
        self._restart_in = 0
        self.episodes = 0
        self.reset()

    # ----- to implement -----
    def reset(self) -> None:
        raise NotImplementedError

    def update(self, fi: FrameInput) -> None:
        raise NotImplementedError

    def draw(self, d: ImageDraw.ImageDraw) -> None:
        raise NotImplementedError

    def oracle(self) -> Action:
        return Action("skip", {})

    # ----- shared -----
    def tick(self, fi: FrameInput) -> None:
        self.frame += 1
        if self.over:
            self._restart_in -= 1
            if self._restart_in <= 0:
                self.over = False
                self.value = 0.0
                self.episodes += 1
                self.reset()
            return
        self.update(fi)

    def end_episode(self) -> None:
        self.over = True
        self._restart_in = RESTART_FRAMES

    def render(self) -> Image.Image:
        img = Image.new("RGB", (W, H), self.bg)
        d = ImageDraw.Draw(img)
        self.draw(d)
        d.text((12, 8), f"SCORE {int(self.value)}", fill=(255, 255, 255), font=_FONT)
        if self.over:
            d.rectangle((140, 190, 500, 290), fill=(0, 0, 0))
            d.text((175, 212), "GAME OVER", fill=(255, 80, 80), font=_BIG)
        return img

    def brief(self) -> dict:
        return {"description": self.description, "controls": self.controls}
