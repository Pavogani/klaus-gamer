"""Strategy library: short input programs the bandit chooses between.

Each macro returns an Action (usually a `sequence`, so the inputs keep running while
the agent thinks). Reactive macros look at the newest percept and are re-issued every
decision; the others run for their whole window and the agent replies `skip`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .compat import Action

WINDOW_MS = 1000


# A `sequence` step is the whole input state for duration_ms: the keys and buttons that
# are down, and (optionally) where the pointer is. What a step leaves out is released.
MAX_STEPS = 200
TAP_GAP_MS = 50            # a key or button must be up this long to count as a new press


def state(keys=(), ms=0, buttons=(), at=None):
    st = {"keys": list(keys), "buttons": list(buttons), "duration_ms": int(ms)}
    if at is not None:
        st["x"], st["y"] = int(at[0]), int(at[1])
    return st


def seq(*parts):
    """Join step lists into one program that ends with everything released."""
    steps = [st for part in parts for st in part][: MAX_STEPS - 1]
    return Action("sequence", {"steps": steps + [state()]})


def hold(keys, ms):
    return [state(keys, ms)]


def tap(key, ms=60, delay=0):
    """Press and release a key, after `delay` ms with nothing held."""
    return ([state((), delay)] if delay else []) + [state([key], ms)]


def click(x, y, delay=TAP_GAP_MS):
    """One left click, then `delay` ms with the button up."""
    return [state((), 50, ["left"], (x, y)), state((), delay, (), (x, y))]


@dataclass
class Ctx:
    c: object          # Controls
    p: object          # Percept
    rng: object        # random.Random
    mem: dict          # per-game scratch memory
    w: int
    h: int


@dataclass
class Macro:
    name: str
    fn: Callable[[Ctx], Action]
    needs: tuple = ()
    reactive: bool = False

    def usable(self, c) -> bool:
        for n in self.needs:
            if n == "mouse" and not c.mouse:
                return False
            if n == "jump" and not (c.jump or "up" in c.move):
                return False
            if n == "fire" and not c.fire:
                return False
            if n == "lr" and not ("left" in c.move and "right" in c.move):
                return False
            if n == "move" and len(c.move) < 2:
                return False
            if n == "keys" and not c.all_keys():
                return False
            if n == "aim" and not (c.aim and c.mouse_fire):
                return False
            if n == "shoot" and not c.shoot:
                return False
            if n == "accel" and not c.accel:
                return False
            if n == "pick" and not item_keys(c):
                return False
        return True


def _jump_key(c):
    return c.jump or c.move.get("up")


def _clamp(ctx, x, y):
    return max(1, min(ctx.w - 2, int(x))), max(1, min(ctx.h - 2, int(y)))


# ------------------------------------------------------------------ key macros
def jump_rhythm(ctx):
    k = _jump_key(ctx.c)
    return seq(*[tap(k, 80, delay=0 if i == 0 else 170) for i in range(4)])


def run_right_jump(ctx):
    r, k = ctx.c.move["right"], _jump_key(ctx.c)
    steps = []
    for _ in range(3):
        steps += hold([r, k] if k else [r], 100) + hold([r], 230)
    return seq(steps)


def strafe_fire(ctx):
    l, r, f = ctx.c.move["left"], ctx.c.move["right"], ctx.c.fire
    first, second = (l, r) if ctx.rng.random() < 0.5 else (r, l)
    return seq(hold([first, f], 300), hold([second, f], 300), hold([f], 200), hold([first, f], 200))


def _player_x(ctx):
    """Best guess at the player's x: a distinct object in the bottom quarter."""
    low = [o for o in ctx.p.outliers if o[1] > ctx.h * 0.72]
    if low:
        ctx.mem["player_x"] = max(low, key=lambda o: o[2])[0]
    else:
        bottom = [b for b in ctx.p.motion_blobs if b[1] > ctx.h * 0.75]
        if bottom:
            ctx.mem["player_x"] = sum(b[0] for b in bottom) / len(bottom)
    return ctx.mem.get("player_x", ctx.w / 2)


def track_fire(ctx):
    l, r, f = ctx.c.move["left"], ctx.c.move["right"], ctx.c.fire
    px = _player_x(ctx)
    threats = [b for b in ctx.p.motion_blobs if ctx.h * 0.1 < b[1] < ctx.h * 0.8]
    if not threats:
        return seq(hold([f], 200))
    tx = max(threats, key=lambda b: b[1])[0]
    keys = [f]
    if tx < px - 15:
        keys.append(l)
    elif tx > px + 15:
        keys.append(r)
    return seq(hold(keys, 200))


def dodge(ctx):
    """Step aside only when something is closing in right ahead of the player."""
    l, r = ctx.c.move["left"], ctx.c.move["right"]
    px = _player_x(ctx)
    reach = ctx.w * 0.09
    ahead = [b for b in ctx.p.motion_blobs if ctx.h * 0.4 < b[1] < ctx.h * 0.82]
    if not any(abs(b[0] - px) < reach for b in ahead):
        return Action("skip", {})
    left_load = sum(s for x, y, s in ahead if px - 3 * reach < x < px - reach)
    right_load = sum(s for x, y, s in ahead if px + reach < x < px + 3 * reach)
    can_left, can_right = px > ctx.w * 0.25, px < ctx.w * 0.75
    if can_left and (left_load < right_load or not can_right):
        return seq(tap(l, 60))
    if can_right:
        return seq(tap(r, 60))
    return Action("skip", {})


def arrow_walk(ctx):
    dirs = list(ctx.c.move)
    cur = ctx.mem.get("walk_dir")
    if cur not in dirs or ctx.mem.get("walk_stalled") or ctx.rng.random() < 0.25:
        cur = ctx.rng.choice(dirs)
    ctx.mem["walk_dir"] = cur
    return seq(hold([ctx.c.move[cur]], 800))


def _wander(ctx, every_s=1.0):
    """A direction to hold, kept for about `every_s`; changed sooner when the view stands still."""
    left = ctx.mem.get("wander_left", 0)
    if left <= 0 or ctx.mem.get("wander_dir") not in ctx.c.move or (ctx.p.change < 0.003 and left < 3):
        ctx.mem["wander_dir"] = ctx.rng.choice(list(ctx.c.move))
        left = int(every_s * 5 * ctx.rng.uniform(0.6, 2.0)) + 1
    ctx.mem["wander_left"] = left - 1
    return ctx.c.move[ctx.mem["wander_dir"]]


def aim_fire(ctx):
    """Hold the fire button on something that moves, while moving about."""
    blobs = ctx.p.motion_blobs[:6]
    old = ctx.mem.get("aim_at")
    if blobs:
        near = [b for b in blobs if old and abs(b[0] - old[0]) + abs(b[1] - old[1]) < ctx.w * 0.15]
        x, y, _ = near[0] if near and ctx.rng.random() < 0.8 else ctx.rng.choice(blobs)
    else:                                      # nothing moves: sweep around the middle
        k = ctx.mem["aim_k"] = ctx.mem.get("aim_k", 0) + 1
        x, y = ctx.w / 2 + ctx.w * 0.3 * math.cos(k), ctx.h / 2 + ctx.h * 0.3 * math.sin(k)
    ctx.mem["aim_at"] = (x, y)
    keys = [_wander(ctx)] if ctx.c.move else []
    return Action("sequence", {"steps": [state(keys, 400, ["left"], _clamp(ctx, x, y)), state()]})


def twin_stick(ctx):
    """Move with one hand, shoot with the other."""
    shoot = ctx.c.shoot[ctx.rng.choice(list(ctx.c.shoot))]
    return seq(hold([_wander(ctx, 0.4), shoot], WINDOW_MS))


def item_keys(c):
    """Keys that pick something to place: single characters that do not also move."""
    return [k for k in c.extra if len(k) == 1 and k not in c.move.values() and k not in c.avoid]


def place(ctx):
    """Point at a spot, pick an item by key, click to place it there."""
    key = ctx.rng.choice(item_keys(ctx.c))
    x, y = _clamp(ctx, ctx.w * ctx.rng.uniform(0.12, 0.88), ctx.h * ctx.rng.uniform(0.12, 0.88))
    return Action("sequence", {"steps": [state((), 100, (), (x, y)), state([key], 100, (), (x, y)),
                                         state((), 50, (), (x, y)), state((), 100, ["left"], (x, y)), state()]})


def drive(ctx):
    """Keep the accelerator down; small steering corrections."""
    side = [ctx.c.move[d] for d in ("left", "right") if d in ctx.c.move]
    steps = hold([ctx.c.accel], 700)
    if side:
        steps += hold([ctx.c.accel, ctx.rng.choice(side)], 150)
    return seq(steps + hold([ctx.c.accel], 250))


def key_mash(ctx):
    keys = ctx.c.all_keys()
    return seq(*[tap(ctx.rng.choice(keys), 80, delay=0 if i == 0 else 120) for i in range(5)])


# ------------------------------------------------------------------ mouse macros
def _fresh(ctx, x, y, radius=30):
    recent = ctx.mem.get("recent_clicks", [])
    return all((x - a) ** 2 + (y - b) ** 2 > radius ** 2 for a, b in recent)


def _remember_clicks(ctx, pts):
    ctx.mem["recent_clicks"] = pts


def click_outliers(ctx):
    pts = [(x, y) for x, y, _ in ctx.p.outliers if _fresh(ctx, x, y)][:1]
    _remember_clicks(ctx, pts)
    if not pts:
        return Action("skip", {})
    return seq(*[click(*_clamp(ctx, x, y)) for x, y in pts])


def click_motion(ctx):
    pts = [(x, y) for x, y, _ in ctx.p.motion_blobs if _fresh(ctx, x, y, 20)][:3]
    _remember_clicks(ctx, pts)
    if not pts:
        return Action("skip", {})
    return seq(*[click(*_clamp(ctx, x, y)) for x, y in pts])


def click_sweep(ctx):
    i = ctx.mem.get("sweep_i", 0)
    pts = []
    for k in range(4):
        j = i + k
        gx, gy = j % 6, (j // 6) % 5
        pts.append(((gx + 0.5) * ctx.w / 6, (gy + 0.8) * ctx.h / 5.5))
    ctx.mem["sweep_i"] = i + 4
    return seq(*[click(*_clamp(ctx, x, y), delay=200) for x, y in pts])


def menu_poke(ctx):
    steps = []
    keys = ctx.c.all_keys()
    if ctx.c.start:                            # the text names the key: take turns through them
        i = ctx.mem["poke_i"] = ctx.mem.get("poke_i", -1) + 1
        return seq(tap(ctx.c.start[i % len(ctx.c.start)], 80))
    for k in ("Enter", "Space"):
        if k not in ctx.c.avoid and (k in keys or not keys):
            steps += tap(k, 80, delay=100 if steps else 0)
    if ctx.c.mouse and not steps:
        steps += click(ctx.w // 2, ctx.h // 2)
    return seq(steps) if steps else Action("skip", {})


MACROS = {m.name: m for m in [
    Macro("jump_rhythm", jump_rhythm, ("jump",)),
    Macro("run_right_jump", run_right_jump, ("lr",)),
    Macro("strafe_fire", strafe_fire, ("lr", "fire")),
    Macro("track_fire", track_fire, ("lr", "fire"), reactive=True),
    Macro("dodge", dodge, ("lr",), reactive=True),
    Macro("arrow_walk", arrow_walk, ("move",)),
    Macro("aim_fire", aim_fire, ("aim",), reactive=True),
    Macro("twin_stick", twin_stick, ("shoot",)),
    Macro("drive", drive, ("accel",)),
    Macro("place", place, ("pick", "mouse")),
    Macro("key_mash", key_mash, ("keys",)),
    Macro("click_outliers", click_outliers, ("mouse",), reactive=True),
    Macro("click_motion", click_motion, ("mouse",), reactive=True),
    Macro("click_sweep", click_sweep, ("mouse",)),
]}

# The text itself asks for these, whatever the genre.
TOLD_PRIORS = {"aim_fire": (6, 1), "twin_stick": (6, 1), "drive": (6, 1)}

# Prior beliefs (alpha, beta) per genre. Unlisted macros start at (1, 1).
GENRE_PRIORS = {
    "platformer": {"run_right_jump": (4, 1), "jump_rhythm": (3, 1)},
    "runner": {"jump_rhythm": (4, 1), "run_right_jump": (2, 1), "dodge": (2, 1)},
    "shooter": {"track_fire": (4, 1), "strafe_fire": (3, 1)},
    "racing": {"dodge": (4, 1), "arrow_walk": (1, 2)},
    "puzzle": {"click_outliers": (4, 1), "click_sweep": (2, 1)},
    "clicker": {"click_motion": (4, 1), "click_outliers": (2, 1)},
    "maze": {"arrow_walk": (4, 1)},
    "sports": {"dodge": (2, 1), "track_fire": (1, 1)},
}
