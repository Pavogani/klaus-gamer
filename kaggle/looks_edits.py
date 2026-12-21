"""Edits of the "looks + lab" notebook, applied by build_looks.py: (old text, new text, times it occurs).

The base notebook is goodpjw2008's public "looks + lab" notebook on Kaggle; the short passages quoted below are theirs.

1. Speed. A decision has 0.2 s. Late ones start one step late and ruin reactive play, and the coach's and the lab's
   screenshots were prepared inside the step (0.15 s and more). They are prepared in the request's own thread now,
   and detection and tracking do the same work with fewer array passes (tests/test_looks_speed.py: same results).
2. The coach and the lab learn about the skills in skills.py (s.steer, s.fly, s.stack).
3. An empty place scores nothing. In our labs the hero often stood in a cleared room or a corner and fired at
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
     "  s.dist(a, b) -> distance of blobs or (x, y) points;", 2),
    ("    away = 'a' if f.x > p.x else 'd'\\n    return f'hold {away}+Mouse {f.x} {f.y}'\\n",
     "    k = s.steer(p, (500, 500), foes, keys='wasd')\\n    return f'hold {k}+Mouse {f.x} {f.y}' if k else f'hold Mouse {f.x} {f.y}'\\n", 2),
    # --- an empty place scores nothing
    ("- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying.",
     "- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying. A room without enemies or "
     "items is DONE: stop firing, line up with the middle of a door or opening and keep walking through it until the screen changes; prefer doors "
     "not used yet. A controller must do this too when it finds no enemies (steer to the door, never stand and fire).\n"
     "- Any game: if the score has not moved for 20 seconds, what you are doing does not work. Say so in LEARNED and change place, target or plan; "
     "never keep firing where no enemy is visible, and do not stay in a corner.", 2),
]
