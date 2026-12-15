"""Stand-in for the competition's gga.protocol.

Built from the Kaggle Data tab description (read Dec 15, 2026), because the real
gga/ package only downloads after joining the competition. Field and tool names
match the Data tab; exact types and parameter names are a best guess.
Once gga/protocol.py is downloaded, diff it against this file and fix any mismatch
(see kaggle/RECONCILE.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Keys the Data tab names; the real list is gga.protocol.NAMED_KEYS.
NAMED_KEYS = {
    "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown",
    "Space", "Enter", "Escape", "Shift", "Control", "Tab", "Backspace",
}

TOOL_NAMES = (
    "click", "move", "drag", "scroll",
    "press_key", "hold_keys", "key_down", "key_up",
    "wait", "sequence", "skip",
)


@dataclass
class Action:
    tool: str
    params: dict = field(default_factory=dict)


@dataclass
class ToolSpec:
    name: str
    description: str = ""
    parameters: dict = field(default_factory=dict)


@dataclass
class Observation:
    image: Any                      # JPEG bytes of the current frame
    frames: list = field(default_factory=list)    # frames since the previous decision point
    history: list = field(default_factory=list)   # up to 8 earlier frames
    info: dict = field(default_factory=dict)      # description, controls, remaining_s, width, height
    last_action: dict | None = None               # how the previous reply went
    elapsed_s: float = 0.0


def default_tools(width: int, height: int) -> list[ToolSpec]:
    xy = {"x": {"type": "integer", "minimum": 0, "maximum": width - 1},
          "y": {"type": "integer", "minimum": 0, "maximum": height - 1}}
    dur = {"duration_ms": {"type": "integer", "minimum": 0, "maximum": 10000}}
    return [
        ToolSpec("click", "Click at (x, y).", {**xy, "button": {"type": "string"}}),
        ToolSpec("move", "Move the mouse to (x, y).", xy),
        ToolSpec("drag", "Drag from (x, y) to (to_x, to_y).",
                 {**xy, "to_x": xy["x"], "to_y": xy["y"]}),
        ToolSpec("scroll", "Scroll at (x, y).", {**xy, "dy": {"type": "integer"}}),
        ToolSpec("press_key", "Press a key, optionally holding it.", {"key": {"type": "string"}, **dur}),
        ToolSpec("hold_keys", "Hold several keys for duration_ms.",
                 {"keys": {"type": "array"}, **dur}),
        ToolSpec("key_down", "Put a key down.", {"key": {"type": "string"}}),
        ToolSpec("key_up", "Release a key.", {"key": {"type": "string"}}),
        ToolSpec("wait", "Replace running inputs, then idle.", dur),
        ToolSpec("sequence", "Timed program of up to 200 steps that runs while you think.",
                 {"steps": {"type": "array", "maxItems": 200}}),
        ToolSpec("skip", "Change nothing.", {}),
    ]
