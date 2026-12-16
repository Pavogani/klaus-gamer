"""Klaus Gamer: a fast, model-light agent for the Generalist Gaming Agent competition.

Layers
1. Perception (perception.py): a few ms per decision, no model.
2. Strategy library (macros.py): short input programs, mostly `sequence` actions
   that keep playing while the agent thinks.
3. Learning while playing (bandit.py): Thompson sampling picks a strategy each
   window, rewarded by score-band changes and penalised by resets (deaths);
   results warm-start later games of the same genre.
4. Optional coach (coach.py): a vision-language model on a background thread whose
   advice boosts a strategy. Off unless KG_COACH_URL is set.

One instance plays all games back to back. A new game is detected when
obs.elapsed_s drops back near 0.
"""
from __future__ import annotations

import io
import os
import random

from .bandit import Bandit, CrossGameMemory
from .coach import make_coach
from .compat import Action
from .controls import guess_genre, parse_controls
from .macros import GENRE_PRIORS, MACROS, TOLD_PRIORS, WINDOW_MS, Ctx, menu_poke
from .perception import Perception, decode
from .starter import Starter, clicked

STUCK_S = 4.0


class Agent:
    def __init__(self):
        self.seed = int(os.environ.get("KG_SEED", "1234"))
        self.memory = CrossGameMemory()
        self.coach = make_coach()
        self.perc = Perception()
        self.starter = Starter()
        self.game_index = -1
        self.last_elapsed = None
        self.log = []          # one dict per finished game (for local analysis)
        self.refused = 0       # replies the harness refused (a format mistake if not 0)
        self._new_game(None)

    # ------------------------------------------------------------------ game state
    def _new_game(self, obs):
        if self.game_index >= 0 and getattr(self, "bandit", None):
            self.memory.absorb(self.genre, self.bandit, self.base_priors)
            self.log.append({"game": self.game_index, "genre": self.genre,
                             "means": {a: round(self.bandit.mean(a), 3) for a in self.bandit.ab}})
        self.game_index += 1
        self.rng = random.Random(self.seed + self.game_index)
        self.perc.reset_game()
        self.starter.new_game()
        self.coach.reset()
        info = (getattr(obs, "info", None) or {}) if obs is not None else {}
        self.brief = str(info.get("description", ""))
        self.controls_text = str(info.get("controls", ""))
        self.c = parse_controls(self.controls_text + " " + self.brief)
        self.genre = guess_genre(self.brief, self.controls_text)
        self.arms = [n for n, m in MACROS.items() if m.usable(self.c)] or ["key_mash"]
        if "key_mash" not in self.arms and self.c.all_keys():
            self.arms.append("key_mash")
        self.base_priors = {**GENRE_PRIORS.get(self.genre, {}), **TOLD_PRIORS}
        priors = self.memory.priors(self.genre, self.base_priors, self.arms)
        self.bandit = Bandit(self.arms, priors, self.rng)
        self.mem = {}
        self.last_click = None                 # (x, y) of the strategy's latest click
        self.macro = None
        self.window_end = -1.0
        self.win_signal = 0.0
        self.win_decisions = 0
        self.win_resets = 0
        self.max_signal = 1e-6
        self.stuck_pokes = 0
        self.decisions = 0

    # ------------------------------------------------------------------ main entry
    def step(self, obs, tools=None):
        t = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        receipt = getattr(obs, "last_action", None) or {}
        # A new game starts its clock again and has no previous reply to report.
        if self.last_elapsed is None or t < self.last_elapsed - 0.5 or (not receipt and self.decisions):
            self._new_game(obs)
        elif any(d.get("code") in ("reload", "relaunch") for d in receipt.get("dropped") or ()
                 if isinstance(d, dict)):
            if self.macro and self.last_click:
                self.starter.links.append(self.last_click)     # a strategy clicked a link
            self.starter.left_page()           # the game restarted: back to its menu
        self.last_elapsed = t
        self.decisions += 1
        if receipt.get("ok") is False:
            self.refused += 1
            if self.refused <= 5:
                print(f"klaus-gamer: refused {receipt.get('tool')}: "
                      f"{receipt.get('error') or receipt.get('reason')}", flush=True)

        p = self.perc.update(obs)
        w, h = p.width, p.height
        ctx = Ctx(self.c, p, self.rng, self.mem, w, h)

        # Score signal: band changes, with constantly changing cells (timers, distance
        # counters) counted at a lower weight by the perception layer's frequency split.
        self.win_signal += p.score_events
        self.win_resets += int(p.reset)
        self.win_decisions += 1

        if self.coach.enabled:
            jpg = obs.image if isinstance(obs.image, (bytes, bytearray)) else self._to_jpeg(obs.image)
            self.coach.submit(jpg, self.brief, self.controls_text, self.arms, t)

        # Start screens, and the same screens again after a game over.
        frames = getattr(obs, "frames", None) or []
        starting = self.starter.step(self.perc.img, t, self.c, self.brief + " " + self.controls_text,
                                     decode(frames[0]) if self.decisions == 1 and len(frames) > 1 else None)
        if starting is not None:
            self.macro, self.window_end = None, -1.0       # not the strategy's doing
            self.win_signal, self.win_decisions, self.win_resets = 0.0, 0, 0
            self.perc.static_s = 0.0
            return starting

        # Stuck: nothing moving for a while and no reward in this window.
        if p.static_s > STUCK_S and self.win_signal == 0:
            self._close_window(force_zero=True)
            self.perc.static_s = 0.0
            self.stuck_pokes += 1
            self.starter.search(t)             # perhaps a menu or a game-over screen
            if self.stuck_pokes % 3 == 1:
                return menu_poke(ctx)

        if t >= self.window_end or self.macro is None:
            self._close_window()
            boost = None
            adv = self.coach.latest()
            if adv:
                boost = {adv["macro"]: 0.3}
            self.macro = self.bandit.choose(boost)
            self.window_end = t + WINDOW_MS / 1000.0
            self.mem["walk_stalled"] = p.change < 0.003
            return self._run(self.macro, ctx)

        if MACROS[self.macro].reactive:
            return self._run(self.macro, ctx)
        return Action("skip", {})

    # ------------------------------------------------------------------ helpers
    def _run(self, name, ctx):
        try:
            action = MACROS[name].fn(ctx)
        except Exception:
            return Action("skip", {})
        if self.starter.is_link(action):
            return Action("skip", {})
        self.last_click = clicked(action) or self.last_click
        return action

    def _close_window(self, force_zero=False):
        if self.macro is None or self.win_decisions == 0:
            return
        sig = self.win_signal / self.win_decisions
        self.max_signal = max(self.max_signal, sig)
        reward = 0.0 if force_zero else sig / self.max_signal
        reward -= 0.5 * min(1, self.win_resets)
        self.bandit.update(self.macro, reward)
        self.win_signal = 0.0
        self.win_decisions = 0
        self.win_resets = 0
        self.macro = None

    @staticmethod
    def _to_jpeg(img_any) -> bytes:
        buf = io.BytesIO()
        decode(img_any).save(buf, format="JPEG", quality=80)
        return buf.getvalue()
