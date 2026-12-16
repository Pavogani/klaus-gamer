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
    start: list = field(default_factory=list)     # keys the text names for starting or restarting
    swipe_start: str | None = None                # direction to drag to start
    shoot: dict = field(default_factory=dict)     # direction -> key, when shooting has its own keys
    aim: bool = False                             # the pointer aims
    mouse_fire: bool = False                      # a mouse button fires
    accel: str | None = None                      # key that drives forward
    avoid: set = field(default_factory=set)       # keys that pause, quit or mute

    def all_keys(self) -> list:
        ks = list(self.move.values()) + [k for k in (self.jump, self.fire) if k] + self.extra
        return [k for k in dict.fromkeys(ks) if k not in self.avoid]


ONE_KEY = r"(?:[a-z0-9]|space(?:bar)?|enter)"
KEY_LIST = rf"{ONE_KEY}(?:(?:\s*,\s*(?:or\s+)?|\s+or\s+|\s+to\s+(?=\d)){ONE_KEY})*(?![\w'])"
NAMES = {"space": "Space", "spacebar": "Space", "enter": "Enter"}


def _keys(listed: str) -> list:
    """'1, 2 or 3' -> 1 2 3;  '1 to 4' -> 1 2 3 4."""
    span = re.fullmatch(r"(\d)\s+to\s+(\d)", listed.strip())
    if span:
        return [str(d) for d in range(int(span[1]), int(span[2]) + 1)]
    return [NAMES.get(k, k) for k in re.findall(rf"\b{ONE_KEY}\b", listed) if k not in ("or", "to")]


def _read_phrases(t: str, c: Controls) -> None:
    """What single sentences say about single keys."""
    t = re.sub(r"['\"]", "", t)
    for sentence in re.split(r"[.;]\s", t + " "):
        starts = re.search(r"\b(start|begin|new game|(?:play|try|go) again|restart|replay|one-player|(?:choose|pick|select) (?:a|your) (?:hero|character|player|fighter|class))\b", sentence)
        for m in re.finditer(rf"\bpress(?:ing)?\s+(?:the\s+)?({KEY_LIST})", sentence):
            for k in _keys(m[1]):
                into = c.start if starts else c.extra
                if k not in into:
                    into.append(k)
        m = re.search(r"\b(?:drag|swipe)\s+(left|right|up|down)\b[^.;,]*\b(?:start|begin|play)\b", sentence)
        if m:
            c.swipe_start = m[1]
        for clause in re.split(r",| and ", sentence):
            m = re.match(rf"\s*(?:press\s+|hold\s+)?({ONE_KEY})(?:\s+key)?\s+(?:to\s+)?(\w+)(.*)", clause)
            if not m:
                continue
            key, verb, rest = NAMES.get(m[1], m[1]), m[2], m[3]
            if re.match(r"paus|quit|mut|exit", verb):
                c.avoid.add(key)
            elif verb.startswith("jump"):
                c.jump = key
            elif re.match(r"(fire|shoot|attack)", verb):
                c.fire = key
            elif re.match(r"(move|steer|turn|go)", verb) and re.findall(r"\b(left|right|up|down)\b", rest):
                c.move[re.findall(r"\b(left|right|up|down)\b", rest)[-1]] = key
    if re.search(r"\b(wasd)\b[^.;,]*\bmov", t) and re.search(r"\barrow(?:s| keys)?\b[^.;,]*\b(shoot|fire|aim)", t):
        c.move, c.shoot = dict(WASD), dict(ARROWS)
    c.aim = bool(re.search(r"\b(mouse|pointer|cursor)\b[^.;]*\baim|\baim[^.;]*\b(mouse|pointer|cursor)\b"
                           r"|\b(shoots?|fires?)\b[^.;,]*\bat the (pointer|cursor|mouse)", t))
    c.mouse_fire = bool(re.search(r"\b(mouse|left|button|click)\b[^.;]*\b(fires?|shoots?)\b", t))
    m = re.search(r"\b(up|w)\b(?: arrow| key)?[^.;,]*\b(accelerat|throttle|gas|drives?)", t)
    if m:
        c.accel = c.move.get("up") or ("w" if m[1] == "w" else "ArrowUp")


def _arrow_dirs(t: str) -> list:
    """Which arrow keys the text offers. Directions named in a sentence about the arrows, or at
    the start of a clause ("Up thrusts"), limit them; "arrow keys" with none means all four.
    Directions elsewhere ("left mouse button", "take the stairs down") do not count."""
    t = re.sub(r"\b(left|right)[- ](?:mouse|click|button)|\([^)]*\)", " ", t)
    one = r"(?:left|right|up|down)"
    found = set()
    for sentence in re.split(r"[.;]\s", t + " "):
        if "arrow" in sentence:
            named = re.findall(rf"\b{one}\b|(?<=\barrow){one}\b", sentence)
            if not named:
                return list(DIRS)
            found.update(named)
        else:
            for clause in re.split(r",| and ", sentence):
                found.update(re.findall(rf"^\s*({one})\s+(?!to\b|the\b|of\b)\w+", clause))
    return [d for d in DIRS if d in found]


def parse_controls(text: str) -> Controls:
    t = (text or "").lower()
    c = Controls()
    if re.search(r"\barrow", t):
        for d in _arrow_dirs(t):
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
    for letter in re.findall(r"\bkey\s+([a-z])\b", t):
        c.extra.append(letter)
    _read_phrases(t, c)
    c.mouse = bool(re.search(r"mouse|click|tap|drag|cursor|touch", t))
    if not c.move and not c.jump and not c.fire and not c.extra and not c.start:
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
