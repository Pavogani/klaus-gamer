"""Turns agent Actions into timed key and mouse events, frame by frame.

Timing follows the Data tab: 20 frames per second (50 ms each). Every reply except
`skip` replaces what is left of the running inputs, and a timed hold it cuts short
is released. Keys put down with `key_down` stay down until `key_up`.

A `sequence` step is an input state, not a tool call: {"keys", "buttons", "x", "y",
"duration_ms"}. Moving to a step presses what is new and lets go of what is missing.
The last step's state stays until another reply changes it, so duration_ms 0 on the
last step means "hold this until my next action" (that is how the official starters
use it). Steps with any other field are refused, so a format mistake shows up here
as a refused action instead of passing unnoticed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .protocol import Action

FRAME_MS = 50
MAX_SEQUENCE_STEPS = 200
STEP_FIELDS = {"keys", "buttons", "x", "y", "duration_ms"}
BUTTONS = {"left", "middle", "right"}
TOOL_FIELDS = {             # required, optional; anything else is refused
    "click": ({"x", "y"}, {"button"}),
    "move": ({"x", "y"}, set()),
    "drag": ({"x", "y", "x2", "y2"}, {"hold_ms", "button"}),
    "scroll": ({"x", "y", "dy"}, {"dx"}),
    "press_key": ({"key"}, {"hold_ms"}),
    "hold_keys": ({"keys", "duration_ms"}, set()),
    "key_down": ({"key"}, set()),
    "key_up": ({"key"}, set()),
    "wait": ({"duration_ms"}, {"release_inputs"}),
    "sequence": ({"steps"}, set()),
}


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
                                "error": f"refused: {exc}", "frame": frame}
            return self.last_status
        # Replace running inputs: drop pending events, release timed holds.
        self.pending = [p for p in self.pending if p[0] < frame]
        for k in list(self.timed_down):
            self.pending.append((frame, "timed_up", (k,)))
        self.pending.extend(events)
        self.pending.sort(key=lambda p: p[0])
        self.last_status = {"tool": action.tool, "ok": True, "frame": frame}
        return self.last_status

    def _compile_steps(self, steps, start: int) -> list:
        if not isinstance(steps, list) or not steps:
            raise ValueError("sequence needs a non-empty list of steps")
        if len(steps) > MAX_SEQUENCE_STEPS:
            raise ValueError(f"sequence has {len(steps)} steps, max {MAX_SEQUENCE_STEPS}")
        out, cursor = [], start
        for i, st in enumerate(steps):
            extra = set(st) - STEP_FIELDS
            if extra:
                raise ValueError(f"step {i} has unknown fields {sorted(extra)}")
            keys = tuple(str(k) for k in st.get("keys", ()))
            buttons = tuple(st.get("buttons", ()))
            if set(buttons) - BUTTONS:
                raise ValueError(f"step {i} has unknown buttons {buttons}")
            if ("x" in st) != ("y" in st):
                raise ValueError(f"step {i} needs both x and y, or neither")
            if "x" in st:
                out.append((cursor, "move", self._clamp(st["x"], st["y"])))
            out.append((cursor, "state", (keys, buttons)))
            cursor += ms_to_frames(st["duration_ms"])
        return out

    def _clamp(self, x, y):
        x, y = int(x), int(y)
        if not (0 <= x < self.w and 0 <= y < self.h):
            raise ValueError(f"point ({x}, {y}) outside the {self.w}x{self.h} viewport")
        return x, y

    def _compile(self, action: Action, start: int) -> list:
        tool, p = action.tool, dict(action.params or {})
        out: list = []
        if tool not in TOOL_FIELDS:
            raise ValueError(f"unknown tool {tool!r}")
        need, may = TOOL_FIELDS[tool]
        if need - set(p) or set(p) - need - may:
            raise ValueError(f"{tool} takes {sorted(need | may)}, got {sorted(p)}")
        if tool == "sequence":
            return self._compile_steps(p["steps"], start)
        if tool == "wait" and p.get("release_inputs"):
            out.append((start, "state", ((), ())))
        evs, _ = self._compile_one(action, start)
        evs = out + evs
        return evs

    def _compile_one(self, a: Action, t: int):
        p = a.params or {}
        if a.tool == "press_key":
            d = max(1, ms_to_frames(p.get("hold_ms", 100)))
            k = str(p["key"])
            return [(t, "timed_down", (k,)), (t + d, "timed_up", (k,))], d
        if a.tool == "hold_keys":
            d = max(1, ms_to_frames(p["duration_ms"]))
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
            tx, ty = self._clamp(p["x2"], p["y2"])
            return [(t, "move", (x, y)), (t, "mdown", ()), (t + 1, "move", (tx, ty)),
                    (t + 2, "mup", ())], 3
        if a.tool == "scroll":
            x, y = self._clamp(p["x"], p["y"])
            return [(t, "move", (x, y)), (t, "scroll", (int(p["dy"]),))], 1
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
            elif kind == "state":       # a sequence step: exactly these keys and buttons are down
                keys, buttons = args
                self.timed_down.clear()
                self.manual_down = set(keys)
                if "left" in buttons and not self.mouse_down:
                    fi.clicks.append(self.mouse)
                self.mouse_down = "left" in buttons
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
        tapped |= {key for _, k, a in due if k == "state" for key in a[0] if key not in before}
        fi.pressed = (now - before) | tapped
        fi.mouse, fi.mouse_down = self.mouse, self.mouse_down
        return fi
