"""Stand-in for the competition's gga.protocol.

Built from public sources (Dec 16, 2026): the Data tab, the two official starter
notebooks, and the public 0.429 notebook. Formats those show in use are marked as such
in kaggle/RECONCILE.md; the rest is still a best guess until gga/protocol.py itself can
be downloaded and diffed against this file.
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
    frames: list = field(default_factory=list)    # (elapsed_s, jpeg) since the previous decision point
    history: list = field(default_factory=list)   # up to 8 earlier (elapsed_s, jpeg)
    info: dict = field(default_factory=dict)      # description, controls, remaining_s, width, height, fps
    last_action: dict | None = None               # how the previous reply went: tool, ok, error, frame
    elapsed_s: float = 0.0
    frame: int | None = None                      # game frame of this observation


def default_tools(width: int, height: int) -> list[ToolSpec]:
    xy = {"x": {"type": "integer", "minimum": 0, "maximum": width - 1},
          "y": {"type": "integer", "minimum": 0, "maximum": height - 1}}
    dur = {"duration_ms": {"type": "integer", "minimum": 0, "maximum": 10000}}
    return [
        ToolSpec("click", "Click at (x, y).", {**xy, "button": {"type": "string"}}),
        ToolSpec("move", "Move the mouse to (x, y).", xy),
        ToolSpec("drag", "Drag from (x1, y1) to (x2, y2).",
                 {"x1": xy["x"], "y1": xy["y"], "x2": xy["x"], "y2": xy["y"]}),
        ToolSpec("scroll", "Scroll at (x, y).", {**xy, "delta_y": {"type": "integer"}}),
        ToolSpec("press_key", "Press a key, optionally holding it.", {"key": {"type": "string"}, **dur}),
        ToolSpec("hold_keys", "Hold several keys for duration_ms.",
                 {"keys": {"type": "array"}, **dur}),
        ToolSpec("key_down", "Put a key down.", {"key": {"type": "string"}}),
        ToolSpec("key_up", "Release a key.", {"key": {"type": "string"}}),
        ToolSpec("wait", "Replace running inputs, then idle.",
                 {**dur, "release_inputs": {"type": "boolean"}}),
        ToolSpec("sequence", "Timed program of up to 200 steps that runs while you think. Each step "
                 "is the full input state: the keys and buttons that are down, and the pointer.",
                 {"steps": {"type": "array", "maxItems": 200, "items": {"type": "object", "properties": {
                     "keys": {"type": "array"}, "buttons": {"type": "array"}, **xy, **dur}}}}),
        ToolSpec("skip", "Change nothing.", {}),
    ]
