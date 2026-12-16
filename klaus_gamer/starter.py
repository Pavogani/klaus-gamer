"""Gets a game past its start screens, and back into play after a game over.

No model: text and buttons are found as compact blocks of edges. Likely start buttons
(centred, button-shaped, highest first) and start keys are tried one at a time, each at
most once per screen. An attempt worked when the screen's text blocks are gone a second
later and what replaced them is not another still menu. Only then is it remembered, and
replayed when that screen comes back (most games return to their menu after a loss). A
click that only leads to another menu (settings, credits) is never repeated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .compat import Action
from .macros import click, seq, state, tap

WORK_W = 800               # analysis width in pixels
CELL = 5                   # grid cell, in analysis pixels
SETTLE_S = 1.0             # how long an attempt gets before it is judged
AWAY_S = 10.0              # gone from a menu this long: that action led into play
MAX_REFILLS = 3            # times a menu's options are tried again when stuck on it
GIVE_UP_S = 20.0           # start-screen search stops this long after it began


@dataclass
class Block:
    x0: int                # analysis pixels
    y0: int
    x1: int
    y1: int


def to_gray(img: Image.Image) -> np.ndarray:
    h = max(CELL, round(img.height * WORK_W / img.width))
    return np.asarray(img.convert("L").resize((WORK_W, h), Image.BILINEAR), dtype=np.float32) / 255.0


def find_blocks(gray: np.ndarray) -> list[Block]:
    """Compact groups of busy cells: words, text lines, outlined buttons."""
    edge = np.zeros_like(gray)
    edge[:, 1:] += np.abs(np.diff(gray, axis=1))
    edge[1:, :] += np.abs(np.diff(gray, axis=0))
    gh, gw = gray.shape[0] // CELL, gray.shape[1] // CELL
    busy = edge[:gh * CELL, :gw * CELL].reshape(gh, CELL, gw, CELL).max(axis=(1, 3)) > 0.25
    joined = busy.copy()                       # bridge the gaps between letters
    for d in (1, 2):
        joined[:, d:] |= busy[:, :-d]
        joined[:, :-d] |= busy[:, d:]
    if joined.mean() > 0.6:                    # texture everywhere: no readable layout
        return []
    todo = set(zip(*(a.tolist() for a in np.where(joined))))
    blocks = []
    while todo:
        stack = [todo.pop()]
        ys, xs = [], []
        while stack:
            y, x = stack.pop()
            ys.append(y)
            xs.append(x)
            for n in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if n in todo:
                    todo.remove(n)
                    stack.append(n)
        if len(ys) >= 8:
            blocks.append(Block(min(xs) * CELL, min(ys) * CELL, (max(xs) + 1) * CELL, (max(ys) + 1) * CELL))
    return blocks


def start_buttons(blocks: list[Block], shape) -> list[Block]:
    """Blocks shaped like a menu button, best guess first."""
    h, w = shape
    scored = []
    for b in blocks:
        bw, bh = (b.x1 - b.x0) / w, (b.y1 - b.y0) / h
        cx, cy = (b.x0 + b.x1) / 2 / w, (b.y0 + b.y1) / 2 / h
        if not (0.02 < bw < 0.5 and 0.025 < bh < 0.2 and (b.x1 - b.x0) > 1.2 * (b.y1 - b.y0)):
            continue
        # centred, tall enough to be a button rather than a line of text, not the title
        score = 1.0 - 2.5 * abs(cx - 0.5) + min(bh, 0.1) * 4 - (0.6 if cy < 0.2 else 0.0) - cy
        scored.append((score, b))
    scored.sort(key=lambda s: -s[0])
    return [b for _, b in scored[:5]]


class Screen:
    """What a screen looks like, by its text blocks, so moving scenery does not matter."""

    def __init__(self, gray: np.ndarray, blocks: list[Block]):
        self.gray = gray
        big = sorted(blocks, key=lambda b: -(b.x1 - b.x0) * (b.y1 - b.y0))
        self.blocks = [b for b in big if (b.y1 - b.y0) < 0.6 * gray.shape[0]][:8]

    def matches(self, gray: np.ndarray) -> bool:
        if gray.shape != self.gray.shape:
            return False
        if len(self.blocks) < 2:
            return float(np.abs(gray - self.gray).mean()) < 0.02
        same = sum(float(np.abs(gray[b.y0:b.y1, b.x0:b.x1] - self.gray[b.y0:b.y1, b.x0:b.x1]).mean()) < 0.06
                   for b in self.blocks)
        return same >= 0.6 * len(self.blocks)


@dataclass
class Menu:
    screen: Screen
    tries: list            # actions not tried here yet
    good: Action | None = None     # the action that led into play
    all: tuple = ()                # every action, to start over when stuck here
    refills: int = 0
    last: Action | None = None     # the latest action tried here, and when this
    seen: float = 0.0              # menu was last on screen


def swipe(direction: str, w: int, h: int) -> Action:
    dx, dy = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[direction]
    at = [(int(w / 2 + dx * w * k), int(h / 2 + dy * h * k)) for k in (-0.25, -0.1, 0.05, 0.25)]
    return seq([state((), 50, (), at[0])] + [state((), 100, ["left"], p) for p in at])


def clicked(action: Action | None) -> tuple | None:
    """Where an action first presses the left button, if it does."""
    for st in (action.params.get("steps") or ()) if action is not None else ():
        if "left" in st["buttons"] and "x" in st:
            return st["x"], st["y"]
    return None


class Starter:
    LINK_PX = 25           # a click this close to a link is the same link

    def __init__(self):
        self.links: list[tuple] = []           # clicks that left the page
        self.reset()

    def new_game(self):
        self.links = []
        self.reset()

    def left_page(self):
        """The page was left and loaded again. Before any play, our last click was a link."""
        spot = clicked(self.pending or (self.now.last if self.now else None))
        if spot and not any(m.good for m in self.menus):
            self.links.append(spot)
        self.reset()

    def is_link(self, action) -> bool:
        spot = clicked(action)
        return spot is not None and any(abs(spot[0] - x) + abs(spot[1] - y) < self.LINK_PX for x, y in self.links)

    def reset(self):
        self.menus: list[Menu] = []
        self.now: Menu | None = None           # the menu the pending action was tried on
        self.pending: Action | None = None
        self.judge_at = 0.0
        self.deadline: float | None = None     # end of the current search; None: not begun
        self.searching = True
        self.prev: np.ndarray | None = None    # the previous decision's picture

    def search(self, t: float):
        """Look for a way out again, e.g. because the game looks stuck."""
        self.searching, self.deadline = True, t + GIVE_UP_S / 2
        menu = self._find(self.prev) if self.prev is not None else None
        if menu is not None and not menu.tries and menu.refills < MAX_REFILLS:
            menu.tries, menu.refills = list(menu.all), menu.refills + 1

    def _attempts(self, controls, text: str, gray, blocks, w: int) -> list[Action]:
        scale = w / WORK_W
        clicks = [seq(click(int((b.x0 + b.x1) / 2 * scale), int((b.y0 + b.y1) / 2 * scale)))
                  for b in start_buttons(blocks, gray.shape)]
        named = [seq(tap(k, 100)) for k in controls.start[:4]]
        if controls.swipe_start:
            named.insert(0, swipe(controls.swipe_start, w, int(gray.shape[0] * scale)))
        keys = [seq(tap(k, 100)) for k in ("Space", "Enter")
                if k not in controls.start and k not in controls.avoid]
        centre = [seq(click(w // 2, int(gray.shape[0] / 2 * scale)))]
        t = text.lower()
        key_start = any(f"{k} to {v}" in t for k in ("space", "enter", "key") for v in ("start", "begin", "play"))
        if controls.mouse and not key_start and not named:
            tries = clicks[:3] + keys + centre + clicks[3:]
        else:
            tries = named + keys + clicks + centre
        return [a for a in tries if not self.is_link(a)]

    @staticmethod
    def _is_menu(gray, prev, blocks) -> bool:
        """Button-like blocks on a screen whose text is standing still."""
        screen = Screen(gray, blocks)
        return (len(screen.blocks) >= 2 and bool(start_buttons(blocks, gray.shape))
                and prev is not None and screen.matches(prev))

    def _find(self, gray) -> Menu | None:
        return next((m for m in self.menus if m.screen.matches(gray)), None)

    def _try(self, menu: Menu, t: float) -> Action | None:
        if not menu.tries:
            return None
        self.now, self.pending, self.judge_at = menu, menu.tries.pop(0), t + SETTLE_S
        menu.last = self.pending
        return self.pending

    def step(self, img: Image.Image, t: float, controls, text: str, earlier=None) -> Action | None:
        """An action while a start screen is up, or None when the game is in play.
        `earlier` is a slightly older picture, used on a game's first decision."""
        gray = to_gray(img)
        prev, self.prev = self.prev, gray
        first = self.deadline is None
        if first:
            self.deadline = t + GIVE_UP_S
            prev = to_gray(earlier) if earlier is not None else None
        if self.pending is not None:
            if t < self.judge_at:
                return Action("skip", {})
            tried, self.pending = self.pending, None
            if not self.now.screen.matches(gray):
                blocks = find_blocks(gray)
                if self._find(gray) is None and not self._is_menu(gray, prev, blocks):
                    self.now.good, self.searching = tried, False       # into play
                    return None
        menu = self._find(gray)
        if menu is not None:
            away, menu.seen = t - menu.seen, t
            if menu.good is None and menu.last is not None and away > AWAY_S:
                menu.good = menu.last          # a quiet game can look like one more menu
            if menu.good is not None:
                return menu.good
            action = self._try(menu, t)
            if action is None:
                self.searching = False
            return action
        if not self.searching or t > self.deadline:
            self.searching = False
            return None
        blocks = find_blocks(gray)
        if not self._is_menu(gray, prev, blocks):
            if first and "start" in text.lower():          # no readable menu, but one is mentioned
                if controls.swipe_start:
                    return swipe(controls.swipe_start, img.width, img.height)
                if controls.start:
                    return seq(tap(controls.start[0], 100))
                keys = [k for k in ("Space", "Enter") if k not in controls.avoid]
                return seq(*[tap(k, 100, delay=100 * i) for i, k in enumerate(keys)])
            self.searching = not first and self.searching
            return None
        tries = self._attempts(controls, text, gray, blocks, img.width)
        self.menus.append(Menu(Screen(gray, blocks), tries, all=tuple(tries), seen=t))
        return self._try(self.menus[-1], t)
