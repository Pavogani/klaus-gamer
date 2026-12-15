"""Turns agent Actions into timed key and mouse events, frame by frame.

Timing follows the Data tab: 20 frames per second (50 ms each). Every reply except
`skip` replaces what is left of the running inputs, and a timed hold it cuts short
is released. Keys put down with `key_down` stay down until `key_up`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .protocol import Action

FRAME_MS = 50
MAX_SEQUENCE_STEPS = 200


def ms_to_frames(ms: float) -> int:
    return max(0, int(math.ceil(ms / FRAME_MS)))


@dataclass
class FrameInput:
    """What the game sees for one frame."""
    keys_down: set = field(default_factory=set)
    pressed: set = field(default_factory=set)       # keys that went down this frame
    clicks: list = field(default_factory=list)      # (x, y) clicks this frame
    mouse: tuple = (0, 0)
    mouse_down: bool = False
    scroll: int = 0


class InputExecutor:
    def __init__(self, width: int, height: int):
        self.w, self.h = width, height
        self.manual_down: set[str] = set()   # from key_down / key_up
        self.timed_down: set[str] = set()    # from press_key / hold_keys
        self.mouse = (width // 2, height // 2)
        self.mouse_down = False
        self.pending: list[tuple[int, str, tuple]] = []   # (frame, kind, args)
        self.last_status: dict = {"ok": True}

    # ---------- replies ----------
    def apply(self, action: Action, frame: int) -> dict:
        """Install a reply at decision-point `frame`. Returns a status dict for obs.last_action."""
        if action is None or action.tool == "skip":
            self.last_status = {"tool": "skip", "ok": True}
            return self.last_status
        try:
            events = self._compile(action, frame)
        except (KeyError, TypeError, ValueError) as exc:
            self.last_status = {"tool": getattr(action, "tool", None), "ok": False,
                                "reason": f"refused: {exc}"}
            return self.last_status
        # Replace running inputs: drop pending events, release timed holds.
        self.pending = [p for p in self.pending if p[0] < frame]
        for k in list(self.timed_down):
            self.pending.append((frame, "timed_up", (k,)))
        self.pending.extend(events)
        self.pending.sort(key=lambda p: p[0])
        self.last_status = {"tool": action.tool, "ok": True}
        return self.last_status

    def _clamp(self, x, y):
        x, y = int(x), int(y)
        if not (0 <= x < self.w and 0 <= y < self.h):
            raise ValueError(f"point ({x}, {y}) outside the {self.w}x{self.h} viewport")
        return x, y

    def _compile(self, action: Action, start: int) -> list:
        tool, p = action.tool, dict(action.params or {})
        out: list = []
        if tool == "sequence":
            steps = p["steps"]
            if len(steps) > MAX_SEQUENCE_STEPS:
                raise ValueError(f"sequence has {len(steps)} steps, max {MAX_SEQUENCE_STEPS}")
            cursor = start
            for st in steps:
                cursor += ms_to_frames(st.get("delay_ms", 0))
                sub = Action(st["tool"], st.get("params", {}))
                if sub.tool in ("sequence", "skip"):
                    raise ValueError(f"{sub.tool} is not allowed inside a sequence")
                evs, length = self._compile_one(sub, cursor)
                out.extend(evs)
                cursor += length
            return out
        evs, _ = self._compile_one(action, start)
        return evs

    def _compile_one(self, a: Action, t: int):
        p = a.params or {}
        if a.tool == "press_key":
            d = max(1, ms_to_frames(p.get("duration_ms", 100)))
            k = str(p["key"])
            return [(t, "timed_down", (k,)), (t + d, "timed_up", (k,))], d
        if a.tool == "hold_keys":
            d = max(1, ms_to_frames(p.get("duration_ms", 200)))
            ks = [str(k) for k in p["keys"]]
            return ([(t, "timed_down", (k,)) for k in ks] +
                    [(t + d, "timed_up", (k,)) for k in ks]), d
        if a.tool == "key_down":
            return [(t, "manual_down", (str(p["key"]),))], 0
        if a.tool == "key_up":
            return [(t, "manual_up", (str(p["key"]),))], 0
        if a.tool == "click":
            x, y = self._clamp(p["x"], p["y"])
            return [(t, "move", (x, y)), (t, "click", (x, y))], 1
        if a.tool == "move":
            return [(t, "move", self._clamp(p["x"], p["y"]))], 0
        if a.tool == "drag":
            x, y = self._clamp(p["x"], p["y"])
            tx, ty = self._clamp(p["to_x"], p["to_y"])
            return [(t, "move", (x, y)), (t, "mdown", ()), (t + 1, "move", (tx, ty)),
                    (t + 2, "mup", ())], 3
        if a.tool == "scroll":
            x, y = self._clamp(p["x"], p["y"])
            return [(t, "move", (x, y)), (t, "scroll", (int(p.get("dy", 100)),))], 1
        if a.tool == "wait":
            return [], ms_to_frames(p.get("duration_ms", 0))
        raise ValueError(f"unknown tool {a.tool!r}")

    # ---------- per frame ----------
    def tick(self, frame: int) -> FrameInput:
        fi = FrameInput()
        before = self.manual_down | self.timed_down
        due = [p for p in self.pending if p[0] <= frame]
        self.pending = [p for p in self.pending if p[0] > frame]
        for _, kind, args in due:
            if kind == "timed_down":
                self.timed_down.add(args[0])
            elif kind == "timed_up":
                self.timed_down.discard(args[0])
            elif kind == "manual_down":
                self.manual_down.add(args[0])
            elif kind == "manual_up":
                self.manual_down.discard(args[0])
                self.timed_down.discard(args[0])
            elif kind == "move":
                self.mouse = args
            elif kind == "click":
                fi.clicks.append(args)
            elif kind == "mdown":
                self.mouse_down = True
            elif kind == "mup":
                self.mouse_down = False
            elif kind == "scroll":
                fi.scroll += args[0]
        now = self.manual_down | self.timed_down
        fi.keys_down = set(now)
        # A key tapped down and up within one frame still counts as pressed.
        tapped = {a[0] for _, k, a in due if k in ("timed_down", "manual_down")}
        fi.pressed = (now - before) | tapped
        fi.mouse, fi.mouse_down = self.mouse, self.mouse_down
        return fi
