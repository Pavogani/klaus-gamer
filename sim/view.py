"""Play a stand-in game yourself, to check the 'human' level in eval/calibration.json.

Needs a display (run it on Legends, not in a headless box). Uses tkinter, which
ships with the python.org Windows installer.

    python -m sim.view --game dash_runner --minutes 2

Your best score prints at the end. If it is far from the 'human' value in
eval/calibration.json, adjust HUMAN_FACTOR in eval/calibrate.py and rerun it.
"""
from __future__ import annotations

import argparse
import time
import tkinter as tk

from PIL import ImageTk

from .games.catalog import GAMES
from .inputs import FRAME_MS, FrameInput

TK_KEYS = {"Left": "ArrowLeft", "Right": "ArrowRight", "Up": "ArrowUp", "Down": "ArrowDown",
           "space": "Space", "Return": "Enter", "Escape": "Escape"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="dash_runner", choices=list(GAMES))
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    game = GAMES[a.game](seed=a.seed)
    root = tk.Tk()
    root.title(f"{game.title}: {game.controls}")
    label = tk.Label(root)
    label.pack()
    down, pressed, clicks = set(), set(), []

    def kd(e):
        k = TK_KEYS.get(e.keysym, e.char or e.keysym)
        if k not in down:
            pressed.add(k)
        down.add(k)

    def ku(e):
        down.discard(TK_KEYS.get(e.keysym, e.char or e.keysym))

    root.bind("<KeyPress>", kd)
    root.bind("<KeyRelease>", ku)
    label.bind("<Button-1>", lambda e: clicks.append((e.x, e.y)))
    end = time.time() + a.minutes * 60
    best = [0.0]

    def loop():
        fi = FrameInput(keys_down=set(down), pressed=set(pressed), clicks=list(clicks))
        pressed.clear()
        clicks.clear()
        game.tick(fi)
        best[0] = max(best[0], game.value)
        photo = ImageTk.PhotoImage(game.render())
        label.configure(image=photo)
        label.image = photo
        if time.time() < end:
            root.after(FRAME_MS, loop)
        else:
            print(f"{a.game}: your best score {best[0]:.1f}")
            root.destroy()

    loop()
    root.mainloop()


if __name__ == "__main__":
    main()
