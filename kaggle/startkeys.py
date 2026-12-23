# ---- [klaus] Start and pause keys are not pressed again and again ---------------------------------------------------
# In our labs whole games were lost this way: a controller that did not find the hero yet tapped "N = new game" at every
# step, and each tap began the countdown again (972 of 1128 steps in one run); a pause key was tapped 425 times in
# another. Every program goes through _send, so the rule holds for the coach, the controllers and the fast actor alike.
# A key counts only if the controls text gives it no other job. build_looks.py puts this file behind kinds.py.
SK_START = re.compile(r'\b(?:re)?start(?:s|ed|ing)?\b|\bnew (?:game|run|round)\b|\b(?:play|try) again\b|\bbegins?\b|\bmenus?\b|\btitle\b|\bretry\b', re.I)
SK_PAUSE = re.compile(r'\b(?:un)?pauses?\b|\bresumes?\b', re.I)
SK_NAMED = (r'\b(?:Enter|Return|Esc(?:ape)?|Space(?:bar)?|Tab|Backspace|Delete|Shift|Ctrl|Control|F\d{1,2})\b|'
            r'(?<![\w\'’])(?:[A-Z](?![\w\'’])|\d(?![\w.%]))|\b[A-Z]{4}\b')
SK_FIRST, SK_LONGEST, SK_QUIET, SK_STILL = 3.0, 24.0, 10.0, 1.4


def sk_read(controls):
    """The keys of a controls text with one job only -> ({start keys}, {pause keys})."""
    jobs = {}
    for sentence in re.split(r'[.;\n]+(?:\s|$)|\s[|/]\s', controls or ''):
        keys = []
        for part in re.split(r',|\band\b(?=[^,]*\b(?:to|for|is|are|\w+s)\b)', sentence):
            part = re.sub(r'\bA(?= [a-z])|\bI\b', ' ', part) if not re.search(r'\bA (?:moves?|goes|is|to|for)\b', part) else part
            named = [k for t in re.findall(SK_NAMED, part) for k in (t if len(t) == 4 and t.isupper() else [t])]
            keys = [k for k in map(norm_key, named) if k] or keys       # "Space to start, to fire": still about Space
            job = 'pause' if SK_PAUSE.search(part) else 'start' if SK_START.search(part) else 'play' if re.search(r'[a-z]{2}', part) else ''
            for k in keys:
                jobs.setdefault(k, set()).add(job)
    only = lambda job: {k for k, v in jobs.items() if v - {''} == {job}}
    return only('start'), only('pause')


class KeyGuard:
    """Says for each press of a start or pause key whether it goes through."""

    def __init__(self, controls=''):
        self.start, self.pause = sk_read(controls)
        self.state, self.dropped, self.drop_t = {}, 0, -99.0

    def ok(self, k, el, still):
        """still = seconds the picture has not moved."""
        s = self.state.setdefault(k, {'pressed': None, 'asked': -99.0, 'gap': SK_FIRST, 'n': 0})
        quiet, s['asked'] = el - s['asked'] > SK_QUIET, el
        since = 1e9 if s['pressed'] is None else el - s['pressed']
        if k in self.pause:                        # hardly ever into a running game; out of a pause again at once
            go = still >= SK_STILL and since >= (2.0 if s['n'] % 2 else 6.0)
            # in a moving picture: the first press (it may start the game from a menu that moves), then very few
            go = go or since >= SK_LONGEST * (1 if s['n'] % 2 else 2)
        else:
            if quiet:
                s['gap'] = SK_FIRST
            go = quiet and since >= SK_QUIET or since >= s['gap'] * (1 if still >= SK_STILL else 2)
            if go:
                s['gap'] = SK_FIRST if quiet else min(SK_LONGEST, 2 * s['gap'])
        if go:
            s['pressed'], s['n'] = el, s['n'] + 1
        else:
            self.dropped, self.drop_t = self.dropped + 1, el
        return go

    def clean(self, ops, el, still):
        """The program without the presses that would do harm."""
        if not self.start and not self.pause:
            return ops
        out, said = [], {}
        for o in ops:
            keys = [o['key']] if o['op'] == 'tap' else o['keys'] if o['op'] == 'hold' else []
            bad = set()
            for k in keys:
                if k in self.start or k in self.pause:
                    if k not in said:
                        said[k] = self.ok(k, el, still)
                    elif said[k]:                  # a second press in the same program
                        said[k] = False
                    if not said[k]:
                        bad.add(k)
            if not bad:
                if o['op'] == 'tap' and keys[0] in said and o['n'] > 1:
                    o = dict(o, n=1)
                out.append(o)
            elif o['op'] == 'hold' and (len(bad) < len(keys) or o['buttons']):
                out.append(dict(o, keys=[k for k in keys if k not in bad]))
        return out


_sk_send0, _sk_new_game0, _sk_step0, _sk_warnings0 = QwenAgent._send, QwenAgent._new_game, QwenAgent._step, QwenAgent._warnings


def _sk_new_game(self):
    _sk_new_game0(self)
    self.key_guard = None


def _sk_step(self, obs, tools):
    self.key_text = str((getattr(obs, 'info', None) or {}).get('controls', ''))
    return _sk_step0(self, obs, tools)


def _sk_send(self, ops, W, H, el, skey):
    try:
        if self.key_guard is None:
            self.key_guard = KeyGuard(self.key_text)
            print('start keys', sorted(self.key_guard.start), 'pause keys', sorted(self.key_guard.pause), flush=True)
        ops = self.key_guard.clean(ops, el, 0.2 * self.turn_still)
    except Exception as e:
        print('key guard error:', repr(e)[:200], flush=True)
    return _sk_send0(self, ops, W, H, el, skey)


def _sk_warnings(self, refused, skey):
    w, g = _sk_warnings0(self, refused, skey), self.key_guard
    if g is not None and self.last_elapsed - g.drop_t < 15.0:
        w += (f"\nHeld back: {', '.join(sorted(k for k, s in g.state.items() if s['asked'] > (s['pressed'] or -1)))} starts the game anew or "
              'pauses it, and pressing it again and again keeps the game from running. It was pressed already: wait for the countdown, then PLAY with the other keys.')
    return w.strip('\n')


QwenAgent._send, QwenAgent._new_game, QwenAgent._step, QwenAgent._warnings = _sk_send, _sk_new_game, _sk_step, _sk_warnings


# ---- [klaus] The opening: no pause key, and no blind clicks while the model, which sees the screen, can click itself ----
SK_BLIND_S = 3.0            # with the model ready, the click sweep down the middle waits this long


def sk_opening(candidates, controls, ready, waited):
    """(start candidates to try now, True if only the blind clicks are left and it is not their turn yet)."""
    start, pause = sk_read(controls)
    ok = [c for c in candidates if not (c.kind == 'tap' and c.keys and norm_key(c.keys[0]) in pause)]
    if not ready or waited >= SK_BLIND_S:
        return ok, False
    seen = [c for c in ok if c.kind == 'tap']
    return seen, bool(ok) and not seen


def sk_wrap_opening(cls, ready):
    """Put sk_opening in front of the start step of the notebook's Agent."""
    candidate0 = cls._start_candidate

    def _start_candidate(self, obs):
        every = self.candidates
        self.sk_wait = False
        try:
            now, wait = sk_opening(every, (obs.info or {}).get('controls', ''), ready(), obs.elapsed_s - self.menu_since)
        except Exception as e:
            print('opening error:', repr(e)[:200], flush=True)
            return candidate0(self, obs)
        if not now and self.worked is None and self.start_option is None:
            self.sk_wait = True                                # nothing to press: the model's turn at once
            return None
        self.candidates = now
        try:
            return candidate0(self, obs)
        finally:
            self.candidates = every
    cls._start_candidate = _start_candidate
