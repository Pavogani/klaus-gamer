# ---- [klaus] What kind of game is this? One short question at the start; a skill that fits plays at once -----------
# The long coach prompt hides the skills: a small model used none of them in six games out of six. This question has
# only the brief and the picture. build_looks.py puts this file behind the lab's cell.
KIND_ASK = """You sort browser games by how they are played. Read the brief and the controls, look at the picture, and answer with one line: the one KIND that fits best, then the keys it asks for.
RUNNER key=<jump key> : the hero runs by itself on the ground, an endless course; the player only jumps or ducks
PADDLE keys=<up or left>,<down or right> start=<key> : a paddle hits a ball back (pong, tennis, breakout)
BLOCKS keys=<left>,<right>,<turn>,<drop> : falling pieces are turned and stacked in a well, full rows vanish (tetris)
MAZE keys=<arrows or wasd> : corridors seen from above, collect all the dots while ghosts or foes chase you
FLYER key=<key> : one single button keeps a bird or helicopter in the air through gaps; no other keys, no shooting
ROOMS walk=<wasd or arrows> shoot=<arrows or wasd> start=<key> : a hero walks with four keys and shoots with four OTHER keys, in rooms seen from above
SHIP : a space ship or tank that turns, moves or shoots (asteroids, invaders)
AIM : a hero or ship that shoots where the mouse points
ROAM : a hero with one fire key explores a big map that scrolls
SNAKE : a snake that grows
CAR : driving or racing
PLATFORM : levels seen from the side with jumps, ledges and an exit
TILES : a board or number puzzle where tiles slide, match or are cleared by clicks
CARDS : cards, dice or a board game against an opponent
BUILD : tower defence, building, managing, clicking for money
OTHER : anything else, or two kinds fit equally well
Names of keys: ArrowUp ArrowDown ArrowLeft ArrowRight Space Enter, or the letter. Example: PADDLE keys=w,s start=Space"""
KIND_PROTECT_S = 40.0      # the skill keeps playing at least this long, whatever the coach says
KIND_RISE_S = 25.0         # ... and as long as the score went up this recently
KIND_POOL = ThreadPoolExecutor(max_workers=1)
KIND_HINT = {
    'RUNNER': ("s.jump", "return s.jump((x0, y0, x1, y1), key='Space'), box = the runner on the ground"),
    'PADDLE': ("s.paddle", "return s.paddle(('up or left key', 'down or right key'), start='start key')"),
    'BLOCKS': ("s.stack", "return s.stack((x0, y0, x1, y1), keys=(left, right, turn, drop)), box = the inside of the well"),
    'MAZE': ("s.route", "return s.route(s.see('player'), (r, g, b) of the dots, [(r, g, b) of the walls], s.all('ghost'))"),
    'FLYER': ("s.fly", "return s.fly(s.see('player'), [(r, g, b) of the walls], key='Space')"),
    'ROOMS': ("s.shoot", "return s.shoot(s.see('player'), None, 'wasd', 'arrows', [(500, 975), (975, 500), (500, 25), (25, 500)], start='Enter')")}


def kind_read(line):
    """'PADDLE keys=q,a start=1' -> ('PADDLE', controller source or None)."""
    m = re.match(r'\W*([A-Za-z]+)', line or '')
    kind = m.group(1).upper() if m else ''
    if kind not in KIND_HINT:
        return kind, None
    names = {k.lower(): k for k in ('ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'Enter')}
    names.update(up='ArrowUp', down='ArrowDown', left='ArrowLeft', right='ArrowRight', spacebar='Space')

    def keys(field):
        m = re.search(field + r'\s*=\s*([^=]*?)(?=\s+\w+\s*=|\s+:|$)', line, re.I)
        got = [re.sub(r'\W', '', k) for k in re.split(r'[,\s/]+', m.group(1))] if m else []
        return [names.get(k.lower()) or k.lower() for k in got if k.lower() in names or re.fullmatch(r'[A-Za-z0-9]', k)]

    def four(field):
        k, text = keys(field), (re.search(field + r'\s*=\s*\W*(\w+)', line, re.I) or [None, ''])[1].lower()
        return ('wasd' if text == 'wasd' or set(k) == set('wasd') else
                'arrows' if text == 'arrows' or len(k) == 4 and all(x.startswith('Arrow') for x in k) else None)
    start = (keys('start') or [''])[0]
    body = None
    if kind == 'RUNNER':
        body = f"s.jump((0, 600, 60, 700), key={(keys('key') or ['Space'])[0]!r}, start={start!r})"      # it finds the runner itself
    elif kind == 'PADDLE' and len(keys('keys')) >= 2:
        body = f"s.paddle({tuple(keys('keys')[:2])!r}, start={start or 'Space'!r})"
    elif kind == 'ROOMS' and four('walk') and four('shoot') and four('walk') != four('shoot'):
        body = (f"s.shoot(s.see('player'), None, {four('walk')!r}, {four('shoot')!r}, "
                f"[(500, 975), (975, 500), (500, 25), (25, 500)], start={start or 'Enter'!r})")
    return kind, body and f'def control(s):\n    return {body}\n'


def kind_whole(out):
    """A coach that answers only 'CODE: return s.route(...)' means a controller: put the def line around it."""
    if 'def control' in out:
        return out
    m = re.search(r'(?im)^[ \t*#]*CODE[ \t*]*:[\s`]*(?:python\s+)?(return[ \t]+s\.\w+\(.*\))[ \t`]*$', out)
    if not m:
        return out
    code = f'def control(s):\n    {m.group(1)}\n'
    try:
        compile(code, 'coach', 'exec')
    except (SyntaxError, ValueError):
        return out
    return out[:m.start()] + 'CODE:\n```python\n' + code + '```\n'


_kind_new_game0, _kind_step0 = QwenAgent._new_game, QwenAgent._step
_kind_advice0, _kind_brief0 = QwenAgent._ctl_advice, QwenAgent._ctl_brief


def _kind_new_game(self):
    _kind_new_game0(self)
    self.kind, self.kind_src, self.kind_fut, self.kind_t, self.kind_tries = '', None, None, None, 0


def _kind_holds(self, el):
    """The skill chosen at the start still has its chance."""
    return self.kind_src is not None and (el - self.kind_t < KIND_PROTECT_S or (self.lab_rise > self.kind_t and el - self.lab_rise < KIND_RISE_S))


def _kind_advice(self, out):
    out = kind_whole(out)
    if _kind_holds(self, self.last_elapsed) and KIND_HINT[self.kind][0] + '(' not in out:
        if self.ctl is not None:
            self.ctl.renewed = self.last_elapsed
        return
    _kind_advice0(self, out)


def _kind_brief(self, el):
    text = _kind_brief0(self, el)
    if self.kind in KIND_HINT:
        name, line = KIND_HINT[self.kind]
        text += (f'\nREADY-MADE SKILL: this is a {self.kind.lower()} game and {name} plays it far better than ACT or code of your own. '
                 f'Answer CODE with these two lines, filled in:\ndef control(s):\n    {line}'
                 + ('. It is playing already: answer CODE: keep, unless you can give it a better box or keys.' if self.kind_src and self.ctl is not None
                    and self.ctl.on else ''))
    return text


def _kind_tick(self, obs):
    el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
    if self.kind_fut is None and not self.kind and self.kind_tries < 2 and MANAGER.ready():
        self.kind_tries += 1
        im = Image.open(io.BytesIO(obs.image)).convert('RGB')
        ask = self._brief(getattr(obs, 'info', None) or {}) + '\nOne line:'
        self.kind_fut = (KIND_POOL.submit(FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME).generate, KIND_ASK, [im], ask, '', 60, 'line'), self.game_epoch)
    elif self.kind_fut is not None and self.kind_fut[0].done():
        fut, epoch = self.kind_fut
        self.kind_fut = None
        if epoch == self.game_epoch:
            line = fut.result()
            self.kind, src = kind_read(line)
            self.ctl_events.append(f'kind {el:.1f}s: {line[:100]}')
            print(f'kind of game at {el:.1f}s: {line[:100]!r}', flush=True)
            if src and self.ctl is None:
                self.kind_src, self.kind_t = src, el
    if _kind_holds(self, el) and len(self.ctl_samples) and (self.ctl is None or not self.ctl.on and el - self.ctl.stop_t > 0.5):
        if self.ctl is None:                                   # first start, or thrown out after errors
            _kind_advice0(self, 'CODE:\n```python\n' + self.kind_src + '```')
            if self.ctl is None:
                print('kind controller refused:', self.ctl_note[:200], flush=True)
                self.kind_src = None
        else:                                                  # a menu, a new level or a still picture stopped it: go on
            self.ctl.on, self.ctl.still, self.ctl.renewed = True, 0, el
            self.ctl_cur = self.ctl_prev = None


def _kind_step(self, obs, tools):
    res = _kind_step0(self, obs, tools)
    try:
        _kind_tick(self, obs)
    except Exception as e:
        print('kind error:', repr(e)[:200], flush=True)
    return res


QwenAgent._new_game, QwenAgent._step = _kind_new_game, _kind_step
QwenAgent._ctl_advice, QwenAgent._ctl_brief = _kind_advice, _kind_brief
