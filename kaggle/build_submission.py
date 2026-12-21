"""Build a submission notebook: a public model notebook with Klaus Gamer as its safety net.

    python kaggle/build_submission.py --base <folder of the base submission> --out <new folder>
        --title "Klaus Gamer 02 safety net"

The base is a copy of ozertuu's public "GGA Agent 0.429+" notebook (its own credits stay in it). Changes:
- while the model server loads, restarts or is gone, Klaus Gamer plays instead of blind probes;
- a controller the model sends without its CODE: label is used, not dropped;
- the start step tries the start keys named in the controls first, and never a pause key;
- number keys can be pressed: "tap 1" no longer parses to nothing;
- the controller instructions say that many games need fresh presses, not held keys;
- the controller instructions name Point(x, y), which the coach replaced with a forbidden type(...);
- a new controller runs a few calls before the coach is asked again, so the coach sees what it did;
- in live games the coach's ACT plays once when its reply arrives (before, only turn games played it);
- the controller's blob finder lists moving blobs before static ones (a centre-line dash was taken for
  pong's ball), and the paddle advice stops with a wait instead of '', which kept the key held;
- with no player found yet, the controller advice alternates movement keys (s.me() needs them to change);
- controllers get s.cross (where a ball will cross a line, bounces included) and s.go (a timed press);
- s.find and s.moving take a box, so an obstacle is not lost in one blob with the ground it stands on;
- in turn games the coach is told to chain every move it is sure of, not one move per 10-second reply;
- in the scored rerun, a model server that cannot start no longer ends the notebook. In an ordinary
  save it still does, so the problem is seen before submitting.
Every edit must match exactly once, so a changed base notebook fails here and not on Kaggle.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EDITS = [
    # the model server may fail in the rerun
    ("""    FLASH_ARGS, FLASH_ENV = _prepare_flashnext(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or ""), str(WHEELHOUSE_DIR))
    threading.Thread(target=precache, args=(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or FLASH_MODEL_DIR)),
                     kwargs={"threads": 8}, daemon=True).start()
    print("\\n" + shlex.join(FLASH_ARGS) + "\\n")
    launch_flash()
""", """    try:
        FLASH_ARGS, FLASH_ENV = _prepare_flashnext(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or ""), str(WHEELHOUSE_DIR))
        threading.Thread(target=precache, args=(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or FLASH_MODEL_DIR)),
                         kwargs={"threads": 8}, daemon=True).start()
        print("\\n" + shlex.join(FLASH_ARGS) + "\\n")
        launch_flash()
    except Exception as e:
        if not RERUN:
            raise
        FLASH_ARGS = None
        print('model server failed to start, Klaus Gamer plays alone:', repr(e)[:500])
"""),
    ("""    MANAGER.wait_until(SERVE_AT_S)
""", """    try:
        if FLASH_ARGS is not None or _flash_healthy():
            MANAGER.wait_until(SERVE_AT_S)
    except Exception as e:
        if not RERUN:
            raise
        print('serving without the model:', repr(e)[:500])
"""),
    # Klaus Gamer plays whenever the model does not
    ("""            ops = parse_program(UNSTICK[self.unstick_i % len(UNSTICK)])
            self.unstick_i += 1
            return self._send(ops, W, H, el, None), 1.0
""", """            self.last_tool = None
            return self.klaus.step(obs, tools), 0.0
"""),
    ("""        self.table, self._tools_id = ToolTable([]), None
        self._new_game()
""", """        self.table, self._tools_id = ToolTable([]), None
        self.klaus = KlausGamer()
        self._new_game()
"""),
    # a controller sent without its "CODE:" label was dropped: 32 of 124 in our first lab run
    ("""        m = re.search(r'(?im)^[ \\t*#]*CODE[ \\t*]*:', out)
        if not m:
            return
        rest = out[m.end():]
""", """        m = re.search(r'(?im)^[ \\t*#]*CODE[ \\t*]*:', out)
        if m:
            rest = out[m.end():]
        else:
            m = re.search(r'```[ \\t]*(?:python|py)?[ \\t]*\\n(?=[\\s\\S]*?def control)', out, re.I)
            if not m:
                return
            rest = out[m.start():]
"""),    # the start step tries the start keys the controls name first, and never a pause key
    ("""        super()._new_game(info)
        if getattr(self, 'gemma', None) is not None:
""", """        super()._new_game(info)
        if info is not None:
            self.candidates = named_first(info["controls"], self.candidates)
        if getattr(self, 'gemma', None) is not None:
"""),
    # "tap 1" parsed to nothing (the 1 was taken for a count): number keys could never be pressed
    ("""        verb = toks[0].lower().rstrip(':')
        args = toks[1:]
""", """        verb = toks[0].lower().rstrip(':')
        args = toks[1:]
        if verb in ('tap', 'press', 'key', 'hold', 'keys') and args and re.fullmatch(r'\\d(\\+\\S+)?', args[0]):
            args = ['Digit' + args[0]] + args[1:]
"""),
    # held keys never moved the tetris pieces (found at 158 s) nor restarted invaders: tell the coach up front
    # and '' keeps the held key down, so "'' when close" overshot: stop with a wait instead
    ("""'hold ArrowRight' when right, '' when close.\\nCODE: keep keeps""",
     """'hold ArrowRight' when right, 'wait 50' when close ('' would keep the key held). """
     """For a ball, aim at s.cross(...) and move with s.go(...), do not chase its present place. A paddle that """
     """touches a wall or panel joins its blob: find it with s.moving() and remember its place in s.mem.\\nA held key repeats """
     """only in some games. Falling blocks, """
     """grid moves, menus, start and restart keys often need a fresh press: there return 'tap ArrowLeft' (one """
     """step per call; number keys are tap 1, tap 2, ...), and when a held key moves nothing, switch to taps."""
     """\\nCODE: keep keeps"""),
    # the next request left the moment a reply with new code was read, so the coach always saw its new
    # controller at "0 calls" and rewrote it (radius, pong): let it run a little first
    ("""        if need_plan and self.pending_plan is None and BACKGROUND_COACH.available():
""", """        if (need_plan and self.ctl is not None and self.ctl.on and self.ctl.n < 8
                and el - self.ctl.t0 < 4.0 and self.frozen < 3):
            need_plan = False
        if need_plan and self.pending_plan is None and BACKGROUND_COACH.available():
"""),
    # radius and underrun lost controllers that built a stand-in point with type(...): name Point, which exists
    ("""s.mem -> dict kept between calls;""",
     """s.mem -> dict kept between calls;  Point(x, y) -> a blob at that spot (a remembered position);"""),
    ("""            return None, f'{node.id} is not allowed'
""", """            return None, f'{node.id} is not allowed' + (' (for a stand-in point use Point(x, y))'
                                                        if node.id in ('type', 'object') else '')
"""),
    # live games: the coach's ACT was only a note, never played (pong never pressed its start key "1")
    ("""        self.ctl_samples = deque(maxlen=3)  # recent views for compile-time controller dry-run
""", """        self.ctl_samples = deque(maxlen=3)  # recent views for compile-time controller dry-run
        self.coach_ops, self.coach_until = None, -1.0   # the coach's ACT, played once when its reply arrives
"""),
    ("""        if allow_actions:
            self._ctl_advice(out)
            self._turn_advice(fields)
""", """        if allow_actions:
            before = self.ctl
            self._ctl_advice(out)
            self._turn_advice(fields)
            self._coach_act(fields, before)
"""),
    ("""    def _convo_trim(self, info, el):
""", """    def _coach_act(self, fields, before):
        \"\"\"Live games: the coach's ACT plays once when its reply arrives. While a controller it already
        had keeps playing, only an ACT with a press or click plays (start, restart, menu), not held
        steering from a screenshot seconds old. A new controller plays after it: the ACT is often its start key.\"\"\"
        ops = parse_program('ACT: ' + fields['ACT']) if fields.get('ACT') else []
        moves = any(o.get('op') != 'wait' for o in ops)
        press = any(o.get('op') in ('tap', 'click', 'clicks', 'type') for o in ops)
        old_ctl = self.ctl is not None and self.ctl.on and self.ctl is before
        self.coach_ops = ops if moves and not self.turn_hold and (press or not old_ctl) else None

    def _convo_trim(self, info, el):
"""),
    ("""        # The coach's controller plays every grid point between model replies (variant C).
""", """        # The coach's ACT plays once; the controller or the actor goes on when it has run.
        if self.coach_ops:
            ops, self.coach_ops = self.coach_ops, None
            self.mode = 'coach'
            act = self._send(ops, W, H, el, skey)
            self.coach_until = el + min(2.0, self.lat_est + self.last_prog_s)
            return act, 0.0
        if el < self.coach_until and not refused:
            self.mode = 'coach'
            return Action('skip'), 0.0

        # The coach's controller plays every grid point between model replies (variant C).
"""),
    # pong: the controller took the first small white blob for the ball, and largest-first that was a
    # dash of the centre line, so the paddle chased a fixed spot. Moving blobs now come before static ones.
    ("""    order = [int(i) for i in _np.argsort(-cnt[1:], kind='stable') + 1 if cnt[i] >= min_n][:limit]
""", """    if static is not None and static.shape == (h, w):
        fixed = _np.bincount(plab, weights=static.ravel().astype(_np.float64), minlength=n + 1) >= 0.9 * cnt
    else:
        fixed = _np.zeros(n + 1, bool)
    order = [int(i) for i in _np.lexsort((-cnt[1:], fixed[1:])) + 1 if cnt[i] >= min_n][:limit]
"""),
    # gauntlet: the player stands still while fire is held, so 'hold ArrowRight+Space' never left the first room and
    # the coach decided the keyboard was dead (local check: direction + fire 0 movement, direction alone runs)
    # binding: while s.me() was None the controller held a+s, which pinned the player in a corner, and
    # s.me() needs the movement keys to change 3 times before it can find anyone: so it never did
    ("""if you cannot find it, fire or keep still rather than hold one direction (that pins it in a corner).""",
     """if you cannot find it, alternate opposite movement keys each call ('hold a' if s.n % 2 else 'hold d') """
     """rather than hold one direction: that pins it in a corner, and s.me() finds the player only after the """
     """movement keys have changed a few times. In some games firing roots the player to the spot: if it does """
     """not move while a direction and fire are held together, the keys are not broken; hold the direction """
     """alone to travel, and add fire only while a target is lined up."""),
    ("""s.t -> seconds running;""", """s.t -> seconds running;  s.n -> calls so far;"""),
    # kaboom and blackhole: one click per reply, a reply every 10-25 s, so 11-18 moves in 4 minutes
    ("""chain several moves with ; only when you are sure of them, and check""",
     """chain with ; every move you are already sure of while the board stays in place (safe cells, a """
     """known sequence of moves; put wait 300 between moves that animate): each reply takes about 10 """
     """seconds, so one move per reply wastes most of the game. Check"""),
    ("""-> blobs of that colour, largest first;""",
     """-> blobs of that colour, moving ones first, then largest first (static ones last);"""),
    # pong: chasing the ball's current place always came late (0 points in every lab). Aiming at where it will
    # cross the paddle's line, with timed presses, scored 2 2 2 against 1 0 1 for chasing (3 local runs each)
    ("""    def lead(self, blob, seconds=0.2):
        return lead(self, blob, seconds)
""", """    def lead(self, blob, seconds=0.2):
        return lead(self, blob, seconds)

    def cross(self, blob, x=None, y=None, lo=0, hi=999):
        \"\"\"Where blob will cross the vertical line x (its y there) or the horizontal line y (its x there),
        bouncing between lo and hi; None while it moves away or its speed is not known yet.\"\"\"
        px, py = self._xy(blob)
        key = ('_cross', x, y)
        last = self.mem.get(key)
        self.mem[key] = (self.t, px, py)
        if last is None or not 0.05 < self.t - last[0] < 0.7 or _math.hypot(px - last[1], py - last[2]) > 400:
            return None
        dt = self.t - last[0]
        vx, vy = (px - last[1]) / dt, (py - last[2]) / dt
        if x is None:
            px, py, vx, vy, x = py, px, vy, vx, y
        if x is None or abs(vx) < 20 or (x - px) * vx <= 0:
            return None
        span = max(1.0, hi - lo)
        p = (py + vy * (x - px) / vx - lo) % (2 * span)
        return int(lo + (p if p <= span else 2 * span - p))

    def go(self, pos, target, neg, plus, speed=500, near=12):
        \"\"\"A timed press that brings pos to target: neg lowers it, plus raises it, at speed units a second.\"\"\"
        last = self.mem.get('_go')
        if last is not None and self.t - last[0] < 0.35:
            pos = pos + last[1]                       # the last press still runs: it is not on screen yet
        d = target - pos
        if abs(d) <= near:
            self.mem['_go'] = (self.t, 0.0)
            return 'wait 50'
        ms = int(min(200, max(30, 1000 * abs(d) / max(1.0, speed))))
        self.mem['_go'] = (self.t, (1 if d > 0 else -1) * speed * ms / 1000.0)
        return f'hold {plus if d > 0 else neg} {ms}'
"""),
    ("""s.lead(blob, 0.2) -> predicted (x, y) ahead of moving blob\\n""",
     """s.lead(blob, 0.2) -> predicted (x, y) ahead of moving blob\\n  s.cross(ball, x=100, lo=20, hi=980) -> """
     """the y where the ball will cross the line x=100, bouncing off walls at y=20 and y=980 (with y=900 """
     """instead of x: the x where it crosses y=900); None while it moves away\\n  s.go(p.y, target_y, 'ArrowUp', 'ArrowDown', """
     """speed=600) -> the timed command that moves you there (first key: smaller x or y; speed = your units """
     """per second)\\n"""),
    # trex: the dinosaur, the ground line and the cacti touch, so they were one blob as wide as the screen and the
    # controller saw no cactus. Looking only above the ground: 171 to 1098 points against 61 (local, 4 min)
    ("""    def find(self, rgb, tol=CTL_TOL, min_n=1):
        key = ('f', tuple(int(v) for v in list(rgb)[:3]), int(tol), int(min_n))
""", """    @staticmethod
    def _boxed(mask, box):
        if box is None:
            return mask
        h, w = mask.shape
        x0, y0, x1, y1 = box
        (x0, x1), (y0, y1) = sorted((max(0, x0), max(0, x1))), sorted((max(0, y0), max(0, y1)))
        part = (slice(int(y0 * h / 1000), int(y1 * h / 1000) + 1), slice(int(x0 * w / 1000), int(x1 * w / 1000) + 1))
        out = _np.zeros_like(mask)
        out[part] = mask[part]
        return out

    def find(self, rgb, tol=CTL_TOL, min_n=1, box=None):
        box = None if box is None else tuple(float(v) for v in box)
        key = ('f', tuple(int(v) for v in list(rgb)[:3]), int(tol), int(min_n), box)
"""),
    ("""            self._cache[key] = ctl_blobs(d <= tol, min_n=min_n, img=self._cur, static=self._static)
""", """            self._cache[key] = ctl_blobs(self._boxed(d <= tol, box), min_n=min_n, img=self._cur, static=self._static)
"""),
    ("""    def moving(self, tol=CTL_TOL, min_n=1):
        key = ('m', int(tol), int(min_n))
""", """    def moving(self, tol=CTL_TOL, min_n=1, box=None):
        box = None if box is None else tuple(float(v) for v in box)
        key = ('m', int(tol), int(min_n), box)
"""),
    ("""                self._cache[key] = ctl_blobs(ctl_motion_mask(self._cur, self._prev, tol), min_n=min_n,
""", """                self._cache[key] = ctl_blobs(self._boxed(ctl_motion_mask(self._cur, self._prev, tol), box), min_n=min_n,
"""),
    ("""  s.moving() -> blobs that changed since the last call;""",
     """  Things of one colour that touch are ONE blob: a player, the ground line and an obstacle standing on it come """
     """back as one wide blob. Then look only where it matters: s.find(rgb, tol, box=(x0, y0, x1, y1)), e.g. the """
     """strip ahead of a runner and above the ground, box=(300, 400, 999, 700); s.moving(box=...) too. blob.x0, """
     """blob.x1, blob.y0, blob.y1 = edges.\\n  s.moving() -> blobs that changed since the last call;"""),
]

NAMED_FIRST = '''
def named_first(controls, candidates):
    """The public start step's inputs, with the named start keys in front and the pause keys left out."""
    from klaus_gamer.controls import parse_controls
    from o1_actions import parse_option
    try:
        told = parse_controls(controls)
        avoid = {f"tap {k}".lower() for k in told.avoid}
        named = [o for o in (parse_option(f"tap {k}") for k in told.start) if o is not None]
        out, seen = [], set()
        for o in [*named, *candidates]:
            if o.label not in seen and o.label.lower() not in avoid:
                seen.add(o.label)
                out.append(o)
        return out or candidates
    except Exception as e:
        print('named_first failed:', repr(e)[:200])
        return candidates
'''


def cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(True)}


def package_cells(folder="/kaggle/working/klaus"):
    cells = [cell(f"# Klaus Gamer: plays while the model server is not available\n"
                  f"import os, sys\nos.makedirs('{folder}/klaus_gamer', exist_ok=True)\nsys.path.insert(0, '{folder}')\n")]
    for f in sorted((ROOT / "klaus_gamer").glob("*.py")):
        cells.append(cell(f"%%writefile {folder}/klaus_gamer/{f.name}\n" + f.read_text(encoding="utf-8")))
    cells.append(cell("from klaus_gamer.agent import Agent as KlausGamer\n" + NAMED_FIRST))
    return cells


def build(base: Path, out: Path, title: str):
    meta = json.loads((base / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((base / meta["code_file"]).read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"]]
    for old, new in EDITS:
        at = [i for i, s in enumerate(sources) if old in s]
        if len(at) != 1 or sources[at[0]].count(old) != 1:
            raise SystemExit(f"edit matches {len(at)} cells, expected 1:\n{old}")
        sources[at[0]] = sources[at[0]].replace(old, new)
    for c, s in zip(nb["cells"], sources):
        c["source"] = s.splitlines(True)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    agent = next(i for i, s in enumerate(sources) if "class QwenAgent:" in s)
    nb["cells"][agent:agent] = package_cells()
    if nb.get("nbformat_minor", 0) >= 5:
        for i, c in enumerate(nb["cells"]):
            c.setdefault("id", f"kg{i}")
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    meta.update(id=f"{meta['id'].split('/')[0]}/{slug}", title=title, code_file=f"{slug}.ipynb", is_private=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{len(nb['cells'])} cells -> {out / meta['code_file']}\nkernel id {meta['id']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", required=True)
    a = ap.parse_args()
    build(a.base, a.out, a.title)