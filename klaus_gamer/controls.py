"""Reads the game's brief (description + controls) into keys the agent may use,
and guesses the genre from its words."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

DIRS = ("left", "right", "up", "down")
ARROWS = {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown"}
WASD = {"left": "a", "right": "d", "up": "w", "down": "s"}


@dataclass
class Controls:
    move: dict = field(default_factory=dict)      # direction -> key
    jump: str | None = None
    fire: str | None = None
    extra: list = field(default_factory=list)     # other named keys
    mouse: bool = False

    def all_keys(self) -> list:
        ks = list(self.move.values()) + [k for k in (self.jump, self.fire) if k] + self.extra
        return list(dict.fromkeys(ks))


def parse_controls(text: str) -> Controls:
    t = (text or "").lower()
    c = Controls()
    if re.search(r"\barrow", t):
        # "arrow keys" alone means all four; named directions ("left and right arrow
        # keys", "ArrowLeft") limit it to those.
        named = [d for d in DIRS if re.search(rf"\b{d}\b|arrow{d}", t)]
        for d in (named or DIRS):
            c.move[d] = ARROWS[d]
    if re.search(r"\bwasd\b", t):
        for d in DIRS:
            c.move.setdefault(d, WASD[d])
    space = bool(re.search(r"\bspace", t))
    if re.search(r"jump", t):
        m = re.search(r"(space|arrowup|up arrow|\bw\b|\bz\b|\bx\b)[^.]*jump|jump[^.]*(space|arrowup|up arrow)", t)
        c.jump = "Space" if (space or not m) else "ArrowUp"
        if m and ("arrowup" in m.group(0) or "up arrow" in m.group(0)) and not space:
            c.jump = "ArrowUp"
    if re.search(r"fire|shoot|attack", t):
        if space:
            c.fire = "Space"
        elif re.search(r"\bz\b", t):
            c.fire = "z"
        elif re.search(r"\bx\b", t):
            c.fire = "x"
        elif not re.search(r"click|mouse|tap", t):
            c.fire = "Space"      # unnamed fire key: Space is the common default
    if space and "Space" not in (c.jump, c.fire):
        c.extra.append("Space")
    if re.search(r"\benter\b", t):
        c.extra.append("Enter")
    for letter in re.findall(r"\b(?:key|press)\s+([a-z])\b", t):
        c.extra.append(letter)
    c.mouse = bool(re.search(r"mouse|click|tap|drag|cursor|touch", t))
    if not c.move and not c.jump and not c.fire and not c.extra:
        c.mouse = True
    return c


GENRE_WORDS = {
    "platformer": ["platform", "jump", "ledge", "climb"],
    "runner": ["run as far", "endless", "distance", "dash", "runner"],
    "shooter": ["shoot", "fire", "invader", "enemy", "enemies", "bullet", "asteroid"],
    "racing": ["race", "drive", "lane", "car", "track", "speed"],
    "puzzle": ["puzzle", "match", "tile", "odd", "slide", "solve", "level"],
    "clicker": ["click the", "targets", "pop", "tap the", "whack"],
    "maze": ["maze", "collect", "ghost", "dots", "gems"],
    "sports": ["ball", "goal", "paddle", "score a", "pong", "golf"],
    "strategy": ["build", "defend", "tower", "resource", "upgrade"],
    "rhythm": ["rhythm", "beat", "music", "timing"],
}


def guess_genre(description: str, controls: str) -> str:
    t = f"{description} {controls}".lower()
    scores = {g: sum(t.count(w) for w in ws) for g, ws in GENRE_WORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"
