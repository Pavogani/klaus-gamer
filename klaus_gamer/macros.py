"""Strategy library: short input programs the bandit chooses between.

Each macro returns an Action (usually a `sequence`, so the inputs keep running while
the agent thinks). Reactive macros look at the newest percept and are re-issued every
decision; the others run for their whole window and the agent replies `skip`.
"""
from __future__ import annotations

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
    for k in ("Enter", "Space"):
        if k in keys or not keys:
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
    Macro("key_mash", key_mash, ("keys",)),
    Macro("click_outliers", click_outliers, ("mouse",), reactive=True),
    Macro("click_motion", click_motion, ("mouse",), reactive=True),
    Macro("click_sweep", click_sweep, ("mouse",)),
]}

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
