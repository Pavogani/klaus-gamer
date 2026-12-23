# ---- [klaus] The coach: a usable controller sooner (build 22) ----
# Three ideas from jiaweiliu159's public notebook "GGA 0429 Plus Generic Fixes" (Apache License 2.0,
# https://www.kaggle.com/code/jiaweiliu159/gga-0429-plus-generic-fixes): a short first reply, a "controller first" rule
# in the prompt, and asking again at once after a rejected or dropped controller. Written anew for this notebook; changed:
#   - a first reply whose code is cut off is asked for again with the full budget (theirs falls back to a reply without thinking)
#   - the rule names our ready-made skills and leaves a controller that already plays alone
#   - the limit of two repairs in a row ends only after a controller has run for 5 s, not as soon as one is accepted
CF_FIRST = 600              # tokens of reasoning for the first reply of a game (COACH_THINK for all others)
CF_REPAIRS, CF_WINDOW_S, CF_GOOD_S = 2, 10.0, 5.0
CF_RULE = (
    '\nCONTROLLER FIRST: in a game that moves by itself (action, shooter, dodging, runner, racing, paddle, flying) single taps come too '
    'late. Give CODE a controller in your FIRST reply: one line with a ready-made skill (s.steer, s.fly, s.jump, s.paddle, s.route, s.shoot, '
    's.stack) when one fits, otherwise a short one that finds the player and the nearest target, moves and acts, and returns DONE on a menu. '
    'If CONTROLLER says one is running and the score rises, answer CODE: keep. Menus, puzzles, turn-based, idle and management games: CODE: none.')
CF_QUICK = ('QUICK FIRST READ: think briefly and answer now with your best SCREEN, PLAN and ACT, and a short CODE for a game that moves by '
            'itself. You can improve it in your next reply.')
CF_REPAIR = ('REPAIR: nothing is playing, because {why}. Send the WHOLE controller again without that fault, and simpler, '
             'or one line with a ready-made skill.')
_cf_now = threading.local()


def cf_cut(ch):
    """True if this reply ends in the middle of its code."""
    out = re.sub(r'(?s)<think>.*?</think>', '', ((ch.get('message') or {}).get('content') or ''))
    return ch.get('finish_reason') == 'length' and ('```' in out or 'def control' in out)


_cf_post0, _cf_converse0 = FlashNextBackend._post_full, FlashNextBackend._converse


def _cf_post(self, body, timeout):
    full = getattr(_cf_now, 'full', None)
    if full is None:                                           # not the first reply of a game
        return _cf_post0(self, body, timeout)
    if full == 0:                                              # the first request: the short budget
        _cf_now.full = body
        body = dict(body, max_tokens=max(1, body['max_tokens'] - COACH_THINK + min(CF_FIRST, COACH_THINK)))
        OURS_STATS['cf_first'] = OURS_STATS.get('cf_first', 0) + 1
    ch, usage = _cf_post0(self, body, timeout)
    if cf_cut(ch):
        full, _cf_now.full = _cf_now.full, None                # once
        OURS_STATS['cf_full'] = OURS_STATS.get('cf_full', 0) + 1
        ch, usage = _cf_post0(self, full, 150)
    return ch, usage


def _cf_converse(self, convo, *a, **k):
    _cf_now.full = 0 if convo.turns == 0 else None
    try:
        return _cf_converse0(self, convo, *a, **k)
    finally:
        _cf_now.full = None


FlashNextBackend._post_full, FlashNextBackend._converse = _cf_post, _cf_converse


_cf_new_game0, _cf_plan0, _cf_advice0, _cf_stop0 = QwenAgent._new_game, QwenAgent._plan_request, QwenAgent._ctl_advice, QwenAgent._ctl_stop


def _cf_new_game(self):
    _cf_new_game0(self)
    self.cf_t, self.cf_n, self.cf_start = -1e9, 0, None        # when a controller failed, failures in a row, start of the one that runs


def cf_failed(self, el):
    self.cf_t, self.cf_n, self.cf_start = el, self.cf_n + 1, None


def cf_due(self, el):
    """Ask the coach now, not at the next regular time?"""
    if self.ctl is not None and self.ctl.on:
        if self.cf_start is not None and el - self.cf_start >= CF_GOOD_S:
            self.cf_n = 0
        return False
    return self.cf_n <= CF_REPAIRS and 0 <= el - self.cf_t <= CF_WINDOW_S


def _cf_advice(self, out):
    n, was = len(self.ctl_events), self.ctl
    _cf_advice0(self, out)
    if any(str(e).startswith('reject') for e in list(self.ctl_events)[n:]):
        if self.ctl is None or not self.ctl.on:                # an older one may still be playing
            cf_failed(self, self.last_elapsed)
    elif self.ctl is not None and self.ctl is not was and self.ctl.on:
        self.cf_start = self.last_elapsed


def _cf_stop(self, why, el, drop=False):
    had = self.ctl is not None
    _cf_stop0(self, why, el, drop)
    if had and drop:
        cf_failed(self, el)


def _cf_plan(self, info, el, refused):
    extra = [CF_QUICK] if self.convo.turns == 0 else []
    if cf_due(self, el) and self.ctl_note:
        extra.append(CF_REPAIR.format(why=self.ctl_note[:300]))
        OURS_STATS['cf_repair'] = OURS_STATS.get('cf_repair', 0) + 1
    self.cf_t = -1e9                                           # asked
    system, pictures, *rest = _cf_plan0(self, info, el, refused)

    def finish():
        imgs, text = pictures()
        return imgs, '\n'.join([text] + extra)
    return (system + CF_RULE, finish, *rest)


QwenAgent._new_game, QwenAgent._plan_request, QwenAgent._ctl_advice, QwenAgent._ctl_stop = _cf_new_game, _cf_plan, _cf_advice, _cf_stop
