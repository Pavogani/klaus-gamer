"""Edits of the "looks + lab" notebook, applied by build_looks.py: (old text, new text, times it occurs).

The base notebook is goodpjw2008's public "looks + lab" notebook on Kaggle; the short passages quoted below are theirs.

1. Speed. A decision has 0.2 s. Late ones start one step late and ruin reactive play, and the coach's and the lab's
   screenshots were prepared inside the step (0.15 s and more). They are prepared in the request's own thread now,
   and detection and tracking do the same work with fewer array passes (tests/test_looks_speed.py: same results).
2. The coach and the lab learn about the skills in skills.py (s.steer, s.fly, s.stack, s.route, s.paddle, s.jump, s.shoot).
3. A fire key held for long is pressed anew, and controllers are no longer thrown out for a while loop, a variable
   called open or an object without a box.
4. Start and pause keys, and the blind clicks of the opening, are held back when they do harm (startkeys.py).
5. An empty place scores nothing. In our labs the hero often stood in a cleared room or a corner and fired at
   nothing for a minute and more, next to an open door.
"""

LAZY = '''        self.view_box = self.box

        def finish(imgs=list(imgs), lines=list(text), fbox=self.fbox):          # [klaus] runs in the coach's thread
            imgs = [(t, self._view(Image.open(io.BytesIO(j)).convert('RGB'), fbox)) for t, j in imgs]
            ages = ', '.join(f'{el - t:.0f} s ago' for t, _ in imgs[:-1])
            diff = self._diff_image(imgs[-2][1], imgs[-1][1]) if len(imgs) >= 2 else None
            if diff is not None:
                lines.append(f'Screenshots: {ages + ", " if ages else ""}and NOW, then a CHANGES image: the pixels '
                             'that changed from the screenshot before NOW to NOW in their own colours, everything '
                             'unchanged dark grey.')
                imgs = imgs + [(el, diff)]
            else:
                lines.append(f'Screenshots: {ages + ", " if ages else ""}and NOW (last).'
                             + (' Nothing changed between the last two.' if len(imgs) >= 2 else ''))
            return [im for _, im in imgs], '\\n'.join(lines)
'''

EDITS = [
    # --- the coach's pictures, in its own thread
    ('''        ages = ', '.join(f'{el - t:.0f} s ago' for t, _ in imgs[:-1])
        diff = self._diff_image(imgs[-2][1], imgs[-1][1]) if len(imgs) >= 2 else None
        if diff is not None:
            text.append(f'Screenshots: {ages + ", " if ages else ""}and NOW, then a CHANGES image: the pixels '
                        'that changed from the screenshot before NOW to NOW in their own colours, everything '
                        'unchanged dark grey.')
            imgs = imgs + [(el, diff)]
        else:
            text.append(f'Screenshots: {ages + ", " if ages else ""}and NOW (last).'
                        + (' Nothing changed between the last two.' if len(imgs) >= 2 else ''))
''', LAZY, 1),
    ("[im for _, im in imgs], '\\n'.join(text), 'SCREEN:', T('PLAN_MAX_TOKENS')",
     "finish, None, 'SCREEN:', T('PLAN_MAX_TOKENS')", 1),
    ("imgs = [(bb[0], self._view(Image.open(io.BytesIO(bb[1])).convert('RGB')))] + imgs", "imgs = [bb[:2]] + imgs", 1),
    ("        return [(t, self._view(Image.open(io.BytesIO(j)).convert('RGB'))) for t, j in chosen + [now]]",
     "        return chosen + [now]                 # [klaus] (time, jpeg): the request's thread makes the views", 1),
    ('''    def _view(self, frame):
        """What the model sees: the game area (or the whole frame), at least UPSCALE_TO px, grid on top."""
        im = frame.crop(self.fbox) if self.fbox else frame.copy()
''', '''    def _view(self, frame, fbox=0):
        """What the model sees: the game area (or the whole frame), at least UPSCALE_TO px, grid on top."""
        fbox, here = (self.fbox, True) if fbox == 0 else (fbox, False)
        im = frame.crop(fbox) if fbox else frame.copy()
''', 1),
    ('''        self.view_box = self.box
        return grid_overlay(im) if GRID_OVERLAY else im''', '''        if here:
            self.view_box = self.box
        return grid_overlay(im) if GRID_OVERLAY else im''', 1),
    ('''        self.current = self.pool.submit(self.client.generate, *request)
        return self.current''', '''        self.current = self.pool.submit(self._run, request)
        return self.current

    def _run(self, request):
        if callable(request[1]):
            request = (request[0], *request[1](), *request[3:])
        return self.client.generate(*request)''', 1),
    # --- the lab's pictures, in its own thread
    ("    return [im for _, im in self._plan_images(el)[-2:]], '\\n'.join(text)",
     '''    pics, fbox = self._plan_images(el)[-2:], self.fbox
    return (lambda: [self._view(Image.open(io.BytesIO(j)).convert('RGB'), fbox) for _, j in pics]), '\\n'.join(text)''', 1),
    ('''        OURS_STATS['lab_rounds'] += 1
        try:
''', '''        OURS_STATS['lab_rounds'] += 1
        try:
            images = images() if callable(images) else images
''', 1),
    # --- motion inside the last step: half-size grey decode is enough
    ('''                motion = float(np.abs(_small(Image.open(io.BytesIO(b))) - _small(Image.open(io.BytesIO(a)))).mean())
''', '''                a, b = Image.open(io.BytesIO(a)), Image.open(io.BytesIO(b))
                for im_ in (a, b):
                    im_.draft('L', (im_.size[0] // 4, im_.size[1] // 4))
                motion = float(np.abs(_small(b) - _small(a)).mean())
''', 1),
    # --- blobs: work on the mask's pixels only
    ('''    plab = _np.repeat(_np.repeat(lab, C, 0), C, 1)[:h, :w]
    plab = _np.where(mask, plab, 0).ravel()
    cnt = _np.bincount(plab, minlength=n + 1)
''', '''    yb, xb = _np.nonzero(mask)
    lb = lab[yb // C, xb // C]
    cnt = _np.bincount(lb, minlength=n + 1)
''', 2),
    ('''    X = _np.tile(_np.arange(w), h)
    Y = _np.repeat(_np.arange(h), w)
    sx = _np.bincount(plab, weights=X, minlength=n + 1)
    sy = _np.bincount(plab, weights=Y, minlength=n + 1)
    sel = plab > 0
    lb, xb, yb = plab[sel], X[sel], Y[sel]
''', '''    sx = _np.bincount(lb, weights=xb, minlength=n + 1)
    sy = _np.bincount(lb, weights=yb, minlength=n + 1)
''', 2),
    ("        px = img.reshape(-1, 3)[sel]\n", "        px = img[yb, xb]\n", 2),
    ("weights=static.ravel()[sel].astype(_np.float64)", "weights=static[yb, xb].astype(_np.float64)", 2),
    # --- tracking: the candidate pairs in one array pass
    ('''        for i, tr in enumerate(self.tracks):
            for j, b in enumerate(objs):
                r = b.n / max(1, tr['n'])
                if 0.5 <= r <= 2.0 and _near_rgb(b.rgb, tr['rgb']):
                    d = _math.hypot(b.x - tr['x'], b.y - tr['y'])
                    if known_shift:                # or it moved with the scene
                        d = min(d, _math.hypot(b.x - tr['x'] - gx, b.y - tr['y'] - gy))
                    if d <= CTL_TRACK_R:
                        cand.setdefault(i, []).append((d, j))
''', '''        if self.tracks and objs:
            A = _np.array([(k['x'], k['y'], max(1, k['n']), *k['rgb']) for k in self.tracks], _np.float64)[:, None]
            B = _np.array([(b.x, b.y, b.n, *b.rgb) for b in objs], _np.float64)[None]
            r = B[..., 2] / A[..., 2]
            dx, dy = B[..., 0] - A[..., 0], B[..., 1] - A[..., 1]
            D = _np.hypot(dx, dy)
            if known_shift:                        # or it moved with the scene
                D = _np.minimum(D, _np.hypot(dx - gx, dy - gy))
            ok = (r >= 0.5) & (r <= 2.0) & (D <= CTL_TRACK_R) & (_np.abs(B[..., 3:] - A[..., 3:]).max(-1) <= 48)
            for i, j in zip(*(k.tolist() for k in _np.nonzero(ok))):
                cand.setdefault(i, []).append((float(D[i, j]), j))
''', 2),
    # --- the skills, for the coach and the lab
    ("  s.dist(a, b) -> distance of blobs or (x, y) points;",
     "  s.steer(p, goal, foes, keys='wasd') -> the movement keys ('w+d', '' = none) that take p to goal (a blob, (x, y) or None) and dodge the "
     "moving blobs in foes. It looks 1.3 s ahead and allows for the delay, far better than your own if-else: use it for ALL dodging, chasing and "
     "collecting; keys: 'wasd', 'arrows', 'leftright', 'updown', 'ad' or 'ws'\\n"
     "  s.fly(p, walls, key='Space') -> the whole line for a one-button flyer (flappy bird, helicopter); it learns gravity and the flap and plans "
     "through the gaps. p = the flyer, walls = list of the wall colours [(r, g, b)]. Just: return s.fly(p, [(46, 139, 46)])\\n"
     "  s.stack((x0, y0, x1, y1), cols=10, rows=20, keys=('ArrowLeft', 'ArrowRight', 'ArrowUp', 'Space')) -> the whole line for a "
     "falling-block game (Tetris): it finds the pieces, plans the landings, turns, moves and drops. Box = the inside of the well (not the "
     "preview), keys = left, right, turn, drop. Never write your own; just: return s.stack((400, 50, 700, 950)). If pieces land in the wrong "
     "columns, correct the box, cols or rows\\n"
     "  s.route(p, goals, walls, foes, keys='arrows', fire='') -> the whole line for a maze or a map with walls (Pac-Man, dungeon, tank or "
     "sokoban-like corridors): the shortest way around the walls to the nearest goal, turning in time, that no foe reaches first; it runs when "
     "cornered. goals = blobs, points or the COLOUR of the things to collect (r, g, b); None = explore. walls = list of the wall colours, foes = "
     "list of blobs. Never write your own way-finding; just: return s.route(p, (255, 255, 255), [(0, 0, 235)], foes)\\n"
     "  s.paddle(keys=('ArrowLeft', 'ArrowRight'), start='Space') -> the whole line for a paddle and a ball (pong, breakout): it finds the ball "
     "and the paddle that answers the keys by itself and is there before the ball. keys = (up, down) for an upright paddle, (left, right) for a "
     "flat one; start = the key that serves or starts. Never look for the paddle yourself; just: return s.paddle(('w', 's'), start='Space')\\n"
     "  s.jump((x0, y0, x1, y1), key='Space', start='') -> the whole line for an endless runner (dinosaur, hurdles): it learns the speed and the "
     "jump and times every jump. Box = the runner when it STANDS on the ground (read it off the grid), start = the key that starts anew if not "
     "the jump key. Never write your own; just: return s.jump((20, 660, 90, 915))\\n"
     "  s.shoot(player, None, 'wasd', 'arrows', doors) -> the whole line for a hero in rooms on one screen (the picture does not scroll) who walks "
     "with four keys and shoots with four others: finds the enemies itself, keeps away from them, shoots, and when nobody is left walks through the "
     "doors, room after room. 'wasd' = keys to walk ('arrows' or a tuple up, down, left, right), 4th = 'arrows' or the one fire key of a hero who "
     "shoots where he looks, doors = middle of each side: return s.shoot(s.see('player'), None, 'wasd', 'arrows', "
     "[(500, 975), (975, 500), (500, 25), (25, 500)], start='Enter'); start = the key that starts a new game\\n"
     "  s.dist(a, b) -> distance of blobs or (x, y) points;", 2),
    ("    away = 'a' if f.x > p.x else 'd'\\n    return f'hold {away}+Mouse {f.x} {f.y}'\\n",
     "    k = s.steer(p, (500, 500), foes, keys='wasd')\\n    return f'hold {k}+Mouse {f.x} {f.y}' if k else f'hold Mouse {f.x} {f.y}'\\n", 2),
    # --- fire keys held for long are pressed anew: many games forget a held key at a new round, then nothing fires
    ('''                    c.last, c.last_t = text, el
                    return self._send(ops, W, H, el, skey), 0.0
''', '''                    c.last, c.last_t = text, el
                    return self._send(self._repress(ops, el), W, H, el, skey), 0.0
''', 1),
    ('''    def _ctl_stop(self, why, el, drop=False):
''', '''    def _repress(self, ops, el):
        held = self.__dict__.setdefault('fire_held', {})
        if any(o['op'] != 'hold' for o in ops):
            held.clear()                               # a tap or a pause lets go anyway
            return ops
        on = set.intersection(*[set(o['keys']) | ({'Mouse'} if 'left' in o['buttons'] else set()) for o in ops])
        on -= {'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'w', 'a', 's', 'd', 'W', 'A', 'S', 'D', 'Shift', 'Control'}
        for k in [k for k in held if k not in on]:
            del held[k]
        for k in on:
            held.setdefault(k, el)
        if not on or el - min(held.values()) < 2.5:
            return ops
        held.update(dict.fromkeys(on, el))
        keys = [k for k in ops[0]['keys'] if k not in on]
        buttons = [b for b in ops[0]['buttons'] if b != 'left' or 'Mouse' not in on]
        return [dict(ops[0], keys=keys, buttons=buttons, ms=50) if keys or buttons else {'op': 'wait', 'ms': 50}] + ops

    def _ctl_stop(self, why, el, drop=False):
''', 1),
    # --- fewer controllers thrown out for harmless things: each one costs 10 to 60 seconds of play
    ('''_BAD_NODES = (_ast.Import, _ast.ImportFrom, _ast.While, _ast.AsyncFunctionDef,''',
     '''_SAFE_BUILTINS['type'] = lambda x: x.__class__
_BAD_NAMES.discard('type')


class _BoundWhile(_ast.NodeTransformer):
    # 'while c: ...' runs as 'for _ in range(400): if not c: break; ...', so it always ends
    def visit_While(self, node):
        self.generic_visit(node)
        if node.orelse:
            return node
        stop = _ast.If(test=_ast.UnaryOp(op=_ast.Not(), operand=node.test), body=[_ast.Break()], orelse=[])
        loop = _ast.For(target=_ast.Name(id='_w', ctx=_ast.Store()), iter=_ast.Call(
            func=_ast.Name(id='range', ctx=_ast.Load()), args=[_ast.Constant(value=400)], keywords=[]),
            body=[stop] + node.body, orelse=[])
        return _ast.fix_missing_locations(_ast.copy_location(loop, node))


def _own_names(tree):
    # names the code assigns itself: a variable called 'open' is not the builtin (which does not exist in there)
    return ({n.id for n in _ast.walk(tree) if isinstance(n, _ast.Name) and isinstance(n.ctx, _ast.Store)}
            | {n.arg for n in _ast.walk(tree) if isinstance(n, _ast.arg)})


_BAD_NODES = (_ast.Import, _ast.ImportFrom, _ast.While, _ast.AsyncFunctionDef,''', 2),
    ('''        return None, f'syntax error line {e.lineno}: {e.msg}'
    for node in _ast.walk(tree):
''', '''        return None, f'syntax error line {e.lineno}: {e.msg}'
    tree = _BoundWhile().visit(tree)
    own = _own_names(tree)
    for node in _ast.walk(tree):
''', 2),
    ('''        if isinstance(node, _ast.Name) and (node.id in _BAD_NAMES or node.id.startswith('__')):
            return None, ''', '''        if isinstance(node, _ast.Name) and ((node.id in _BAD_NAMES and node.id not in own) or node.id.startswith('__')):
            return None, ''', 2),
    ('''        return f'SyntaxError line {e.lineno}: {e.msg}'
    for node in _ast.walk(tree):
''', '''        return f'SyntaxError line {e.lineno}: {e.msg}'
    tree = _BoundWhile().visit(tree)
    for node in _ast.walk(tree):
''', 1),
    ('''            if not OURS_LOOKS or lk is None or name not in lk.items:
                raise KeyError(''', '''            if '_LK' not in globals() and (lk is None or name not in lk.items):       # not boxed yet: play on without it
                b = self.me() if name in ('player', 'me', 'ship', 'hero', 'self') else None
                self._cache[key] = [b] if b is not None else []
                self.seen[('all' if every else 'see', name)] = self._cache[key]
                return list(self._cache[key])
            if not OURS_LOOKS or lk is None or name not in lk.items:
                raise KeyError(''', 2),
    ('''            parts.append('CONTROLLER: ' + self.ctl.status(el) + '\\n' + self.ctl.src)
''', '''            parts.append('CONTROLLER: ' + self.ctl.status(el) + '\\n' + self.ctl.src)
            named = re.findall("s[.](?:see|all)[(] *[^A-Za-z0-9]([A-Za-z0-9_ ]+)[^A-Za-z0-9_ ]", self.ctl.src)
            todo = sorted({n.lower().replace(' ', '_') for n in named} - set(self.looks.items))
            if todo:
                parts.append('NOT NAMED YET: ' + ', '.join(todo) + ' - s.see / s.all find nothing until the OBJECTS line gives a box for each')
''', 1),
    # --- the opening: see startkeys.py
    ("            if obs.elapsed_s - self.menu_since < patience:\n",
     "            if obs.elapsed_s - self.menu_since < patience and not getattr(self, 'sk_wait', False):\n", 1),
    ("    # what the Play cell prints\n    last_action = property(lambda self: self.previous)\n    thought_s = property(lambda self: self.step_s)\n",
     "    # what the Play cell prints\n    last_action = property(lambda self: self.previous)\n    thought_s = property(lambda self: self.step_s)\n\n\n"
     "sk_wrap_opening(Agent, lambda: MANAGER.ready())\n", 1),
    # --- an empty place scores nothing
    ("- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying.",
     "- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying. A room without enemies or "
     "items is DONE: stop firing, line up with the middle of a door or opening and keep walking through it until the screen changes; prefer doors "
     "not used yet. A controller must do this too when it finds no enemies (steer to the door, never stand and fire).\n"
     "- Any game: if the score has not moved for 20 seconds, what you are doing does not work. Say so in LEARNED and change place, target or plan; "
     "never keep firing where no enemy is visible, and do not stay in a corner.\n"
     "- A ship that TURNS with left / right and shoots straight ahead (Asteroids): do not compute its heading, it is too small to read and it turns "
     "too fast. Keep turning one way and fire all the time (return 'hold ArrowRight+Space' in every call) and hardly thrust: that beats aiming.", 2),
]
