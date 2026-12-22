    # [klaus] skills: one-line building blocks for a controller (see kaggle/skills.py in Pavogani/klaus-gamer)
    _KEYSETS = {'arrows': ('ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'), 'wasd': ('w', 's', 'a', 'd'),
                'leftright': (None, None, 'ArrowLeft', 'ArrowRight'), 'updown': ('ArrowUp', 'ArrowDown', None, None),
                'ad': (None, None, 'a', 'd'), 'ws': ('w', 's', None, None)}

    def _speeds(self, blobs):
        """Velocity (grid units per second) of each blob, by nearest match with the last call's blobs."""
        old, now, out = self.mem.get('_sk_old'), [], []
        dt = self.t - old[0] if old else 0.0
        for b in blobs:
            v = (0.0, 0.0)
            if old and 0.05 < dt < 0.7:
                near = [o for o in old[1] if abs(o[2] - b.w) <= 0.5 * max(o[2], b.w) + 8]
                if near:
                    o = min(near, key=lambda o: (o[0] + o[3] * dt - b.x) ** 2 + (o[1] + o[4] * dt - b.y) ** 2)
                    if _math.hypot(o[0] + o[3] * dt - b.x, o[1] + o[4] * dt - b.y) < 90 + 2 * b.w:
                        v = ((b.x - o[0]) / dt, (b.y - o[1]) / dt)
            now.append((b.x, b.y, b.w, v[0], v[1]))
            out.append(v)
        self.mem['_sk_new'] = (self.t, now)
        return out

    def steer(self, p, goal=None, avoid=(), keys='arrows', margin=75):
        """The keys (joined with +, '' = none) that take p towards goal while keeping clear of the moving blobs in avoid."""
        if p is None:
            return ''
        up, down, left, right = self._KEYSETS.get(keys, self._KEYSETS['arrows']) if isinstance(keys, str) else keys
        px, py = self._xy(p)
        r = 0.4 * max(p.w, p.h) if isinstance(p, Blob) else 15.0
        m = self.mem
        if m.get('_sk_t') != self.t:
            m['_sk_t'], m['_sk_old'] = self.t, m.get('_sk_new')
        was, v = m.get('_sk_me'), m.get('_sk_v', 250.0)
        if was and 0.1 < self.t - was[0] < 0.5 and was[3] == was[4] and was[3] != (0, 0):
            seen = _math.hypot(px - was[1], py - was[2]) / (self.t - was[0])
            if 30 < seen < 1200:
                v = m['_sk_v'] = 0.8 * v + 0.2 * seen          # own speed, learned while the direction is steady
        run = was[4] if was else (0, 0)                        # still in force until this call's answer arrives
        if self.t - (was[0] if was else -9.0) > 0.7:
            run = (0, 0)
        dirs = [(x, y) for y in (0, -1, 1) for x in (0, -1, 1)
                if (y >= 0 or up) and (y <= 0 or down) and (x >= 0 or left) and (x <= 0 or right)]
        foes = [b for b in ([avoid] if isinstance(avoid, Blob) else avoid or []) if isinstance(b, Blob)][:40]
        F = _np.array([(b.x, b.y, 0.4 * max(b.w, b.h) + r) + tuple(vv) for b, vv in zip(foes, self._speeds(foes))],
                      dtype=float).reshape(-1, 5)
        ts = _np.arange(1, 14) * 0.1
        N = len(dirs)
        U = _np.array([(x / (_math.hypot(x, y) or 1.0), y / (_math.hypot(x, y) or 1.0)) for x, y in dirs])
        # every plan = one move for 0.2 s, one for 0.4 s and one for the rest; it starts 0.2 s from now
        ia, ib, ic = (k.ravel() for k in _np.meshgrid(*[_np.arange(N)] * 3, indexing='ij'))
        vel = _np.empty((N ** 3, 13, 2))
        vel[:, :2], vel[:, 2:4], vel[:, 4:8], vel[:, 8:] = U[dirs.index(run)], U[ia, None], U[ib, None], U[ic, None]
        path = _np.clip(_np.array([px, py]) + _np.cumsum(vel * v * 0.1, 1), 8, 991)
        cost = (ia != dirs.index(run)) * 1.0 + (ia != ib) * 0.5 + (ib != ic) * 0.5 + (ia == 0) * 0.5
        if len(F):
            gap = _np.hypot(path[:, :, None, 0] - (F[:, 0] + ts[:, None] * F[:, 3]),
                            path[:, :, None, 1] - (F[:, 1] + ts[:, None] * F[:, 4])) - F[:, 2]
            soon = 1.6 - ts
            near = gap.min(2)
            cost = cost + ((near < 0) * soon).sum(1) * 900.0 + ((_np.clip((margin - near) / margin, 0, 1) ** 2) * soon).sum(1) * 2000.0
            edge = _np.minimum(path, 999 - path).min(2)
            cost = cost + (_np.clip((90 - edge) / 90, 0, 1) * 12.0).sum(1)              # corners are traps
        if goal is not None:
            gx, gy = self._xy(goal)
            d = _np.hypot(path[:, :, 0] - gx, path[:, :, 1] - gy)
            cost = cost + 0.4 * d.mean(1) + 0.56 * d.min(1)
        a = dirs[ia[int(_np.argmin(cost))]]
        m['_sk_me'] = (self.t, px, py, run, a)
        return '+'.join(k for k in (up if a[1] < 0 else down if a[1] > 0 else None,
                                    left if a[0] < 0 else right if a[0] > 0 else None) if k)

    def _openings(self, p, walls, tol=40):
        """[(x0, x1, top, bottom)] of the walls at or to the right of p, nearest first; walls = their colours."""
        walls = [walls] if walls and not isinstance(walls[0], (tuple, list)) else list(walls or [])
        H, W, _ = self._cur.shape
        mask = _np.zeros((H, W), bool)
        for c in walls:
            mask |= _np.abs(self._cur - _np.array(list(c)[:3], dtype=_np.int16)).max(-1) <= tol
        x0 = int(_clamp((p.x0 - 60) * W / 1000.0, 0, W - 1))
        body = mask & ~(mask[:, x0:].mean(1) > 0.6)[:, None]   # floor and ceiling strips are not walls to pass
        solid, out, x = body.sum(0) > 0.1 * H, [], x0
        while x < W and len(out) < 6:
            if not solid[x]:
                x += 1
                continue
            end = x
            while end + 1 < W and solid[end + 1:end + 4].any():
                end += 1
            fill, run, start = body[:, x:end + 1].mean(1) > 0.25, [], None
            for i, f in enumerate(list(fill) + [True]):
                if not f and start is None:
                    start = i
                elif f and start is not None:
                    if i - start > 0.05 * H:
                        run.append((start > 0 and i < H, i - start, start, i))   # walls on both sides: the opening
                    start = None
            if run:
                r = max(run)
                out.append((x * 1000.0 / W, (end + 1) * 1000.0 / W, r[2] * 1000.0 / H, r[3] * 1000.0 / H))
            x = end + 1
        return [w for w in out if w[1] > p.x0]

    @staticmethod
    def _flap_fit(q):
        """Gravity and flap speed from the last seconds: after a flap at T, y = y0 - up (t - T) + g (t - T)^2 / 2."""
        h, seg = q['h'], []
        for T, end in zip(q['tap'], q['tap'][1:] + [1e9]):
            pts = [(t, y) for t, y in h if T + 0.03 < t < min(end, T + 0.9)]
            for i in range(1, len(pts)):
                if abs(pts[i][1] - pts[i - 1][1]) < 1 and pts[i][0] - T > 0.45:      # lying on the ground
                    pts = pts[:i]
                    break
            if len(pts) >= 2:
                seg.append((T, pts))
        if sum(len(k[1]) - 1 for k in seg) < 4:
            return
        best = None
        for off in (-0.08, -0.04, 0.0, 0.04):
            A, Y = [], []
            for T, pts in seg:                                 # differences within a segment: y0 drops out
                (t0, y0) = pts[0]
                for t, y in pts[1:]:
                    d, d0 = t - T - off, t0 - T - off
                    A.append((-(d - d0), 0.5 * (d * d - d0 * d0)))
                    Y.append(y - y0)
            A, Y = _np.array(A), _np.array(Y)
            w = _np.ones(len(Y))
            for _ in range(3):                                 # robust: a crash or a wrong match counts less
                sol = _np.linalg.lstsq(A * w[:, None], Y * w, rcond=None)[0]
                r = _np.abs(A @ sol - Y)
                w = 1.0 / _np.sqrt(1.0 + (r / 12.0) ** 2)
            e = float(_np.median(r))
            if 60 < sol[0] < 3000 and 200 < sol[1] < 9000 and (best is None or e < best[0]):
                best = (e, sol[0], sol[1], off)
        if best is not None and best[0] < 25:
            k = 0.5 if q['n'] < 6 else 0.2
            q['n'] += 1
            q['up'] += k * (float(best[1]) - q['up'])
            q['g'] += k * (float(best[2]) - q['g'])
            q['off'] = q.get('off', 0.0) + k * (best[3] - q.get('off', 0.0))

    def fly(self, p, walls, key='Space'):
        """One-button flyer (flap up, fall down) past walls with openings: the whole controller. p = the player,
        walls = the walls' colours. Learns gravity, flap and wall speed, then plans the flaps 1.5 s ahead."""
        if p is None:
            return 'wait 100'
        m, t, lag = self.mem, self.t, 0.2
        q = m.setdefault('_fl', {'h': [], 'tap': [], 'g': 1200.0, 'up': 420.0, 'n': 0, 'sp': 150.0, 'w': [], 'home': float(p.y)})
        y = float(p.y)
        if q['h'] and (t - q['h'][-1][0] > 1.0 or abs(y - q['h'][-1][1]) > 260):         # a new flight
            q.update(h=[], tap=[], w=[], home=y, was=q['home'], runs=([], t), sent=[])
        q['h'] = [k for k in q['h'] if k[0] > t - 4.0] + [(t, y)]
        # A command starts at the next call (0.2 s later, 0.4 s when a decision is late); until then the one before runs.
        ran, start = q.get('runs', ([], t))
        q['tap'] = [k for k in q['tap'] if t - 4.0 < k] + [start + k for k in ran if start + k < t]
        q['runs'] = (q.get('sent', []), t)
        q['sent'] = []
        if len(q['h']) >= 7 and max(k[1] for k in q['h'][-7:]) - min(k[1] for k in q['h'][-7:]) < 4:
            if q['n'] and y > q.get('was', y) + 60:
                q['floor'] = y + p.h / 2.0                     # lying there after a crash: that is the floor
            q['h'], q['home'] = [], y                          # not flying: a start or game-over screen
            q['sent'] = [0.02]
            return f'tap {key}'
        self._flap_fit(q)
        g, up = q['g'], q['up']
        wall = self._openings(p, walls)
        if q['w'] and wall and 0.1 < t - q['w'][0] < 0.5:      # wall speed, from walls with the same opening
            d = [(o[0] - n[0]) / (t - q['w'][0]) for n in wall for o in q['w'][1]
                 if abs(o[2] - n[2]) < 15 and abs(o[3] - n[3]) < 15 and 8 < o[0] - n[0] < 260 and n[0] > 1 and n[1] < 998]
            if d:
                q['sp'] += 0.3 * (sorted(d)[len(d) // 2] - q['sp'])
        q['w'] = (t, wall)
        # where the player is and how fast: the last flap's parabola through the last observations
        off = q.get('off', 0.0)                                # how much later than planned a flap really acts
        taps = [k + off for k in q['tap'] + [t + k for k in q['runs'][0] if k < lag]]
        past = [k for k in taps if k <= t - 0.02]
        if past:
            tau = min(t - past[-1], 1.4)
        elif len(q['h']) > 1:                                  # no flap of ours yet: speed from the last two places
            (ta, ya), (tb, yb) = q['h'][-2:]
            tau = _clamp(((yb - ya) / max(0.05, tb - ta) + 0.5 * g * (tb - ta) + up) / g, 0.0, 1.4)
        else:
            tau = up / g
        pts = [(k, v) for k, v in q['h'][-3:] if not past or k > past[-1] + 0.02]
        arc = lambda d: -up * d + 0.5 * g * d * d
        if len(pts) > 1 and past:                              # average out the noise of single observations
            y = 0.6 * y + 0.4 * sum(v + arc(tau) - arc(k - past[-1]) for k, v in pts) / len(pts)
        dt, todo = 0.04, [k - t for k in taps if k > t - 0.02]
        for i in range(int(round(lag / dt))):                  # what is already decided
            if todo and todo[0] < (i + 0.5) * dt:
                todo.pop(0)
                tau = 0.0
            y += arc(tau + dt) - arc(tau)
            tau += dt
        # plan: V[k][y] = cost to go with k * dt since the last flap; a flap sets k = 0
        n, K, low = 36, 35, q.get('floor', 995.0)
        ys = _np.arange(0.0, 1001.0, 5.0)
        half, rw = p.h / 2.0, p.w / 2.0
        fall = _np.array([arc((k + 1) * dt) - arc(k * dt) for k in range(K)])
        mid = q['home']
        if wall:
            mid = q['home'] = (wall[0][2] + wall[0][3]) / 2
        V = _np.repeat(((ys - mid) ** 2 / 400.0)[None, :], K, 0)
        nxt = _np.minimum(_np.arange(K) + 1, K - 1)
        pos = _np.clip((ys[None, :] + fall[:, None]) / 5.0, 0.0, len(ys) - 1.0)     # where each (k, y) falls to, in cells
        i0 = _np.minimum(pos.astype(int), len(ys) - 2)
        fr, kk = pos - i0, _np.arange(K)[:, None]
        for i in range(n - 1, -1, -1):
            at = lag + (i + 1) * dt
            now = next(((w[2] + w[3]) / 2 for w in wall if w[1] - q['sp'] * at > p.x - rw), None)   # the next opening then
            now = now if now is not None else (wall[-1][2] + wall[-1][3]) / 2 if wall else mid
            c = _np.clip(abs(ys - now) - 20, 0, None) ** 2 / 400.0 + _np.where((ys < half + 5) | (ys > low - half - 8 - 0.05 * up), 4000.0, 0.0)
            for x0, x1, top, bot in wall:
                a0, a1 = x0 - q['sp'] * at, x1 - q['sp'] * at
                if a0 < p.x + rw + 6 + 0.03 * q['sp'] and a1 > p.x - rw - 6 - 0.03 * q['sp']:
                    room = _np.minimum(ys - half - top, bot - half - 0.05 * up - ys)
                    c = c + _np.where(room < 0, 6000.0 + _np.clip(-room, 0, 300) * 20,
                                      1500.0 * _np.exp(-_np.clip(room, 0, 200) / 3.5))
            M = c + V[nxt]
            stay = M[kk, i0] * (1 - fr) + M[kk, i0 + 1] * fr
            flap = stay[:1] + 1.0                              # a flap is k = 0: then it moves as after one
            V = _np.minimum(stay, flap)
            if i < 10:
                q.setdefault('pl', {})[i] = (stay, flap)
        flaps = []
        for i in range(10):                                    # 0.2 s until the next call, 0.2 s more in case it is missed
            stay, flap = q['pl'][i]
            k = int(min(K - 1, round(tau / dt)))
            if _np.interp(y, ys, flap[0]) < _np.interp(y, ys, stay[k]) and (not flaps or i * dt - flaps[-1] > 0.13):
                flaps.append(i * dt)
                tau = 0.0
            y += arc(tau + dt) - arc(tau)
            tau += dt
        q.pop('pl', None)
        q['sent'] = [k + 0.02 for k in flaps]
        out, at = [], 0.0
        for k in flaps:
            if k - at > 0.015:
                out.append(f'wait {int(round((k - at) * 1000))}')
            out.append(f'tap {key}')
            at = k + 0.11                                      # a tap takes 0.11 s of the program
        return '; '.join(out) or 'wait 100'

    @staticmethod
    def _cells(I, box, cols, rows, part):
        """Mean colour of the inner part of every cell, and the colour spread inside them; I = integral images."""
        x0, y0, x1, y1 = box
        cx, cy = (x1 - x0) / cols, (y1 - y0) / rows
        H, W = I.shape[0] - 1, I.shape[1] - 1
        e = (1 - part) / 2
        a = _np.clip(_np.rint(x0 + (_np.arange(cols) + e) * cx), 0, W - 1).astype(int)
        b = _np.clip(_np.maximum(a + 1, _np.rint(x0 + (_np.arange(cols) + 1 - e) * cx).astype(int)), 1, W)
        c = _np.clip(_np.rint(y0 + (_np.arange(rows) + e) * cy), 0, H - 1).astype(int)
        d = _np.clip(_np.maximum(c + 1, _np.rint(y0 + (_np.arange(rows) + 1 - e) * cy).astype(int)), 1, H)
        S = I[d][:, b] - I[c][:, b] - I[d][:, a] + I[c][:, a]
        S = S / ((d - c)[:, None] * (b - a)[None, :])[..., None]
        return S[..., :3], float(_np.clip(S[..., 3:] - S[..., :3] ** 2, 0, None).mean())

    @staticmethod
    def _well(f, B, cols, rows):
        """(score, box) of the well near the rough box B: long straight edges around a grid of square cells."""
        H, W, _ = f.shape
        side = []
        for k in range(4):
            ax = k % 2                                         # 0: a left or right side, 1: top or bottom
            n, u = (W, (B[2] - B[0]) / cols) if ax == 0 else (H, (B[3] - B[1]) / rows)
            lo, hi = (B[1], B[3]) if ax == 0 else (B[0], B[2])
            pad = 0.15 * (hi - lo)
            strip = f[int(max(0, lo + pad)):int(hi - pad)] if ax == 0 else f[:, int(max(0, lo + pad)):int(hi - pad)].swapaxes(0, 1)
            g = _np.median(_np.abs(_np.diff(strip, axis=1)).sum(2), 0) if strip.shape[0] > 2 else _np.zeros(n - 1)
            a, b = int(max(1, B[k] - 2.2 * u)), int(min(n - 1, B[k] + 2.2 * u + 1))
            top = float(g.max()) + 1e-6
            at = sorted(range(a, max(a + 1, b)), key=lambda i: -g[i - 1])[:9]
            side.append([(min(1.0, 1.5 * float(g[i - 1]) / top) - 0.12 * abs(i - B[k]) / u, i) for i in at] + [(0.0, B[k])])
        best = (-1e9, tuple(B))
        for sx0, x0 in side[0]:
            for sx1, x1 in side[2]:
                for sy0, y0 in side[1]:
                    for sy1, y1 in side[3]:
                        if x1 - x0 > cols and y1 - y0 > rows:
                            v = sx0 + sx1 + sy0 + sy1 - 12 * abs(_math.log((x1 - x0) / cols / ((y1 - y0) / rows)))
                            if v > best[0]:
                                best = (v, (float(x0), float(y0), float(x1), float(y1)))
        return best

    @staticmethod
    def _landings(board, shape):
        """[(value, left column)] of dropping shape (list of (row, col) from its corner) on the board; best first."""
        rows, cols = board.shape
        w = 1 + max(c for _, c in shape)
        tops = _np.where(board.any(0), board.argmax(0), rows)
        out = []
        for x in range(cols - w + 1):
            y = min(int(tops[x + c]) - r for r, c in shape) - 1        # the row of its corner when it lands
            if y < 0:
                continue
            b = board.copy()
            for r, c in shape:
                b[y + r, x + c] = True
            full = b.all(1)
            b = _np.vstack([_np.zeros((int(full.sum()), cols), bool), b[~full]])
            h = rows - _np.where(b.any(0), b.argmax(0), rows)
            holes = int(h.sum() - b.sum())
            out.append((0.76 * full.sum() - 0.51 * h.sum() - 0.36 * 2 * holes - 0.18 * _np.abs(_np.diff(h)).sum(), x))
        return sorted(out, reverse=True)

    def stack(self, box, cols=10, rows=20, keys=('ArrowLeft', 'ArrowRight', 'ArrowUp', 'Space')):
        """Falling-block game (Tetris): the whole controller. box = (x0, y0, x1, y1) of the well's inside,
        keys = left, right, rotate, drop. Finds the piece, picks the best landing, checks the move, drops."""
        m, t = self.mem, self.t
        left, right, turn, drop = keys
        q = m.setdefault('_st', {'until': -1.0, 'seen': t, 'box': None, 'cal': 0, 'try': 0, 'rot': {}})
        if t < q['until'] - 0.05:
            return ''                                          # the last program is still being played
        H, W, _ = self._cur.shape
        f = self._cur.astype(_np.float64)
        I = _np.zeros((H + 1, W + 1, 6))
        I[1:, 1:] = _np.concatenate([f, f * f], 2).cumsum(0).cumsum(1)
        B = q['box']
        if B is None or q['cal'] < 12:                         # the coach's box is only roughly right
            e = self._well(f, [v * k / 1000.0 for v, k in zip(box, (W, H, W, H))], cols, rows)
            if B is None or e[0] > q['edge'] + 0.05:
                q['edge'], q['well'] = e
            B = q['well']
            for lo, hi, unit in () if q['edge'] > 3.0 else ((0, 2, (B[2] - B[0]) / cols), (1, 3, (B[3] - B[1]) / rows)):
                tries = []
                for i in range(-2, 3):
                    for j in range(-2, 3):
                        k = list(B)
                        k[lo] += i * unit * 0.1
                        k[hi] += j * unit * 0.1
                        tries.append((self._cells(I, k, cols, rows, 0.8)[1] * (1 + 0.03 * (abs(i) + abs(j))), k))
                B = tuple(min(tries)[1])
            q['box'] = B
        rgb, _ = self._cells(I, B, cols, rows, 0.4)
        bg = q.get('bg')
        if bg is None:                                         # the empty well: the colour most cells are close to
            flat = rgb.reshape(-1, 3)
            near = _np.abs(flat[:, None] - flat[None]).max(-1) < 40
            bg = _np.median(flat[near[near.sum(1).argmax()]], 0)
        full = _np.abs(rgb - bg).max(-1) > 60
        if (~full).sum() > 0.3 * cols * rows:
            q['bg'] = _np.median(rgb[~full], 0)
        if full.sum() >= 4 and q['cal'] < 12:
            q['cal'] += 1
        lab, comps = -_np.ones((rows, cols), int), []          # pieces: neighbours of the same colour
        for r, c in zip(*(k.tolist() for k in _np.nonzero(full))):
            if lab[r, c] >= 0:
                continue
            lab[r, c], todo, cells = len(comps), [(r, c)], []
            while todo:
                y, x = todo.pop()
                cells.append((y, x))
                for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if 0 <= yy < rows and 0 <= xx < cols and full[yy, xx] and lab[yy, xx] < 0 and \
                            _np.abs(rgb[yy, xx] - rgb[y, x]).max() < 40:
                        lab[yy, xx] = len(comps)
                        todo.append((yy, xx))
            comps.append(sorted(cells))
        free = [k for k in comps if 3 <= len(k) <= 5 and all(
            y + 1 < rows and (not full[y + 1, x] or (y + 1, x) in k) for y, x in k)]
        if not free:
            if t - q['seen'] > 2.5:                            # no piece for long: a start or game-over screen
                q.update(seen=t, until=t + 0.4)
                return f'tap {drop}'
            return ''
        q['seen'] = t
        piece = min(free)
        y0, x0 = min(y for y, _ in piece), min(x for _, x in piece)
        shape = tuple((y - y0, x - x0) for y, x in piece)
        board = full.copy()
        for y, x in piece:
            board[y, x] = False
        board[:y0 + 1] &= lab[:y0 + 1] < 0                     # the next piece or text above is not the stack
        forms, s = [shape], shape
        for _ in range(3):                                     # quarter turns clockwise
            hh = 1 + max(y for y, _ in s)
            s = tuple(sorted((x, hh - 1 - y) for y, x in s))
            if s in forms:
                break
            forms.append(s)
        spin = q.get('spin', 1)                                # -1: this game turns the other way
        best = None
        for i, s in enumerate(forms):
            n = i if spin > 0 else (len(forms) - i) % len(forms)
            for v, x in self._landings(board, s)[:1]:
                if best is None or v - 0.02 * n > best[0]:
                    best = (v - 0.02 * n, n, x, s)
        ask = q.pop('ask', None)
        if ask and ask[0] != shape and len(set(map(len, (ask[0], shape)))) == 1 and ask[2] == 1 and shape == ask[3]:
            q['spin'] = spin = -spin
            best = None
        if best is None:
            q['until'] = t + 0.2
            return '' if ask else f'tap {drop}'
        _, n, x, s = best
        if y0 < q.get('y', 99):                                # a new piece came in
            q['try'] = 0
        q['y'] = y0
        go = q['rot'].get((shape, n), 0) if n else 0           # how far this turn moves the corner, learned
        was = q.pop('was', None)
        if was and was[2] == shape:
            q['rot'][was[0]] = x0 - was[1]
        move = x - x0 - go
        if q['try'] >= 4:
            n = move = 0
        if n or move:
            q['try'] += 1
            if n == 1 and len(forms) == 4:
                q['ask'] = (shape, 0, 1, forms[-1] if spin > 0 else forms[1])
            if n:
                q['was'] = ((shape, n), x0 + move, s)
            out = [f'tap {turn} {n}'] if n else []
            if move:
                out.append(f'tap {right if move > 0 else left} {abs(move)}')
            q['until'] = t + 0.2 + 0.12 * (n + abs(move))
            return '; '.join(out)
        far = min([rows - y for y, _ in piece] + [int(r) - y for y, x_ in piece for r in _np.nonzero(board[y:, x_])[0][:1] + y]) - 1
        soft = keys[4] if len(keys) > 4 else 's' if left == 'a' else 'ArrowDown'
        way = q.setdefault('way', 1 if drop == soft else 0)    # 0: drop key, 1: hold down, 2: tap down row by row
        if q.get('fell') and q['fell'][1:3] == (x0, shape) and y0 > q['fell'][0] - 1 and q['fell'][3] >= 6:
            if y0 - q['fell'][0] < 5 and way < 2:              # still up here: this way does not drop in this game
                way = q['way'] = way + 1
        q['fell'] = (y0, x0, shape, far)
        if way == 2:
            n = max(1, min(far, 14))
            q['until'] = t + 0.12 * n
            return f'tap {soft} {n}'
        q['until'] = t + (0.4 if way == 0 else 0.8)
        return f'tap {drop}' if way == 0 else f'hold {soft} 600'

    @staticmethod
    def _wave(free, w, start, limit=None, rate=1.0):
        """Steps from the start cells to every free cell (flat arrays with a blocked rim, -1 = not reached); with
        limit, a cell only counts when we are there before limit says so (the time until an enemy can be there)."""
        dist, open_ = _np.full(free.size, -1, _np.int32), free.copy()
        f, k, tag = _np.unique(start), 0, _np.zeros(free.size, _np.int32)
        dist[f], open_[f] = 0, False
        while f.size:
            k += 1
            n = _np.concatenate((f - 1, f + 1, f - w, f + w))
            n = n[open_[n]]
            if limit is not None and n.size:
                n = n[limit[n] > k * rate]
            i = _np.arange(n.size)
            tag[n] = i
            f = n[tag[n] == i]                                 # every cell once
            open_[f] = False
            dist[f] = k
        return dist

    @staticmethod
    def _big(m, n):
        """The parts of mask m that hold a filled n x n square (what lies outside the picture counts as filled)."""
        def full(a, lo, hi, need):
            a = _np.pad(a, n, constant_values=need)
            I = _np.pad(a.astype(_np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            H, W = a.shape
            y, x = _np.arange(n, H - n), _np.arange(n, W - n)
            k = I[y + hi][:, x + hi] - I[y + lo][:, x + hi] - I[y + hi][:, x + lo] + I[y + lo][:, x + lo]
            return k == n * n if need else k > 0
        return full(full(m, 0, n, True), 1 - n, 1, False)

    def route(self, p, goals=None, walls=(), foes=(), keys='arrows', fire='', tol=40):
        """The whole line that takes p around the walls to the nearest of goals (blobs, points or colours), on a way that no
        foe reaches first; without goals it explores, without a safe way it runs. walls = their colours, fire = a key to hold too."""
        names = self._KEYSETS.get(keys, self._KEYSETS['arrows']) if isinstance(keys, str) else keys
        q = self.mem.setdefault('_wk', {'old': [], 't': -9.0, 'sent': '', 'was': None, 'idle': 0, 'look': None})
        p = self._walker(q, p, goals, walls, names, tol)
        if p is None:                                          # nobody known who obeys the keys: try them one after the other
            q['sent'] = f"hold {names[int(self.t / 0.8) % 4]}{'+' + fire if fire else ''} 450"
        else:
            q['sent'] = self._way(p, goals, walls, foes, names, fire, tol)
        return q['sent']

    def _walker(self, q, p, goals, walls, names, tol):
        """The player in a maze. The given p is only believed while it moves: a box measured on the wrong thing never does.
        Then it is the thing that goes where the keys say. None = not known yet."""
        t, f = self.t, self._cur
        mask = _np.ones(f.shape[:2], bool)
        cols = lambda v: [v] if len(v) == 3 and not isinstance(v[0], (tuple, list, Blob)) else [c for c in v if not isinstance(c, Blob) and len(c) == 3]
        for c, e in [(c, tol) for c in cols(walls or ())[:8]] + [(c, tol + 20) for c in (cols(goals or ()) if not isinstance(goals, Blob) else [])[:4]]:
            mask &= _np.abs(f - _np.array(list(c), dtype=_np.int16)).max(-1) > e
        g = f[::3, ::3][mask[::3, ::3]]                        # the floor: the most common colour that is no wall and no dot
        if len(g):
            k = g >> 4
            k = (k[:, 0].astype(_np.int32) << 8) | (k[:, 1] << 4) | k[:, 2]
            mask &= _np.abs(f - g[k == int(_np.bincount(k, minlength=4096).argmax())].mean(0)).max(-1) > 45
        things = [b for b in ctl_blobs(mask, limit=40, min_n=6, img=f) if 8 <= max(b.w, b.h) <= 130 and max(b.w, b.h) < 3 * min(b.w, b.h) + 9]
        ways = [w for w, name in zip(((0, -1), (0, 1), (-1, 0), (1, 0)), names) if name in _re.split(r'[ +;]+', q['sent'])]
        dt, now, free = t - q['t'], [], list(q['old'])
        for b in things:
            o = min(free, key=lambda o: abs(o['b'].x - b.x) + abs(o['b'].y - b.y) + abs(o['b'].w - b.w), default=None) if 0.05 < dt < 0.7 else None
            if o is not None and abs(o['b'].x - b.x) + abs(o['b'].y - b.y) + abs(o['b'].w - b.w) < 60 + 200 * dt:
                free.remove(o)
                dx, dy = b.x - o['b'].x, b.y - o['b'].y
                far = _math.hypot(dx, dy)
                me = 0.88 * o['me'] + (max(dx * a + dy * e for a, e in ways) / far if far > 4 and ways else 0.0)
            else:
                me = 0.0
            now.append({'b': b, 'me': me})
        q['old'], q['t'] = now, t
        rank = sorted(now, key=lambda o: -o['me'])
        if rank and rank[0]['me'] > 2.6 and (len(rank) < 2 or rank[0]['me'] - rank[1]['me'] > 0.8):
            q['look'] = (rank[0]['b'].rgb, max(rank[0]['b'].w, rank[0]['b'].h))
            q['sure'] = t
        # does the given one move at all?
        if p is not None:
            x, y = self._xy(p)
            moved = q['was'] is None or abs(x - q['was'][0]) + abs(y - q['was'][1]) > 4
            q['idle'], q['was'] = 0 if moved else q['idle'] + bool(ways), (x, y)      # standing without a key says nothing
            here = next((o for o in now if abs(o['b'].x - x) < 25 and abs(o['b'].y - y) < 25), None)
            other = here is not None and rank[0]['me'] > 3.0 and rank[0] is not here and here['me'] < 0.3
            q['bad'] = q.get('bad', 0) + 1 if other else 0
            if q['idle'] < 8 and here is not None and q['bad'] < (2 if q['idle'] > 2 else 8):
                return p
            if here is None and q['idle'] < (8 if q['look'] is None else 3):       # hidden by a ghost or a letter
                return p
        if q['look']:                                          # who it is, by the keys or by the looks of the one who obeyed them
            rgb, size = q['look']
            like = [o for o in now if max(abs(a - c) for a, c in zip(o['b'].rgb, rgb)) < 50 and 0.5 * size < max(o['b'].w, o['b'].h) < 1.8 * size]
            if like:
                b = max(like, key=lambda o: o['me'])['b']
                q['lost'] = t
                return b if p is None or q['idle'] >= 8 or abs(b.x - x) + abs(b.y - y) > size else p
            if t - q.get('lost', t - 9) < 1.0:
                return p
        return None

    def _way(self, p, goals, walls, foes, keys, fire, tol):
        rest = f'hold {fire} 150' if fire else 'wait 100'
        if p is None:
            return rest
        names = self._KEYSETS.get(keys, self._KEYSETS['arrows']) if isinstance(keys, str) else keys
        q, t = self.mem.setdefault('_rt', {'v': 0.0, 'size': 0.0, 'key': None, 'still': 0, 'trail': [], 'aim': None}), self.t
        H, W, _ = self._cur.shape
        c = 1 if min(p.w * W, p.h * H) < 14000 else 2           # pixels per cell
        gh, gw = H // c, W // c
        w = gw + 2
        cell = lambda x, y: (int(_clamp(y * H / 1000.0 / c, 0, gh - 1)) + 1) * w + int(_clamp(x * W / 1000.0 / c, 0, gw - 1)) + 1
        walls = [walls] if len(walls) and not isinstance(walls[0], (tuple, list)) else list(walls)
        mask = _np.zeros((H, W), bool)
        for k in walls[:8]:
            mask |= _np.abs(self._cur - _np.array(list(k)[:3], dtype=_np.int16)).max(-1) <= tol
        size = q['size'] = _clamp(max(0.98 * q['size'], min(p.w * W, p.h * H) / 1000.0 / c), 2.0, 30.0)
        x, y = p.x * W / 1000.0 / c, p.y * H / 1000.0 / c      # in cells
        # own speed and direction, from the last call
        head, was = (0, 0), q.get('was')
        sx, sy = self.shift[0] * W / 1000.0 / c, self.shift[1] * H / 1000.0 / c
        if was and 0.05 < t - was[0] < 0.7:
            dx, dy = x - was[1] - sx, y - was[2] - sy
            far = max(abs(dx), abs(dy))
            if far > 0.6 and far < 4 * size:
                v = far / (t - was[0])                         # top speed: steps with a stop or a turn in them say little
                q['v'] += (1.0 if v > q['v'] else 0.08) * (v - q['v'])
                head = ((1 if dx > 0 else -1), 0) if abs(dx) > abs(dy) else (0, (1 if dy > 0 else -1))
            q['still'] = 0 if far > 0.6 else q['still'] + 1
            q['trail'] = [(a + sx, b + sy) for a, b in q['trail']]
            if q['aim']:
                q['aim'] = (q['aim'][0] + sx, q['aim'][1] + sy, q['aim'][2])
        q['was'] = (t, x, y)
        if not q['trail'] or _math.hypot(q['trail'][-1][0] - x, q['trail'][-1][1] - y) > 2 * size:
            q['trail'] = q['trail'][-60:] + [(x, y)]
        foes = [b for b in ([foes] if isinstance(foes, Blob) else foes or [])][:20]
        single = isinstance(goals, Blob) or (isinstance(goals, tuple) and len(goals) in (2, 3) and not isinstance(goals[0], (tuple, list, Blob)))
        goals = [goals] if single else list(goals or [])
        dots = [k for k in goals if not isinstance(k, Blob) and len(k) == 3]                 # colours: every pixel of them is a goal
        goals = [k for k in goals if isinstance(k, Blob) or len(k) == 2]
        spot = _np.zeros((H, W), bool)
        for k in dots[:4]:
            spot |= _np.abs(self._cur - _np.array(list(k), dtype=_np.int16)).max(-1) <= tol + 20
        # goals and walls can share a colour (white dots, white page): no bigger than the player = goal, else wall
        mask &= ~spot | self._big(spot, int(1.2 * size * c) + 1)
        solid = mask[:gh * c, :gw * c].reshape(gh, c, gw, c).sum((1, 3)) >= c * c / 2.0
        I = _np.zeros((gh + 1, gw + 1), _np.int32)
        I[1:, 1:] = solid.cumsum(0).cumsum(1)
        spot = (spot & ~mask)[:gh * c, :gw * c].reshape(gh, c, gw, c).any((1, 3))
        yy, xx = _np.mgrid[0:gh, 0:gw]
        away = _np.hypot(xx + 0.5 - x, yy + 0.5 - y)
        plan = None
        for room in (0.5, 0.36, 0.2):                          # how much space the player needs, in own sizes
            r = int(round(room * size))
            y0, y1 = _np.clip(_np.arange(gh) - r, 0, gh), _np.clip(_np.arange(gh) + r + 1, 0, gh)
            x0, x1 = _np.clip(_np.arange(gw) - r, 0, gw), _np.clip(_np.arange(gw) + r + 1, 0, gw)
            ok = (I[y1][:, x1] - I[y0][:, x1] - I[y1][:, x0] + I[y0][:, x0]) == 0
            near = _np.where(ok, away, 1e9)
            j = int(near.argmin())
            if near.flat[j] > 1.3 * size:
                continue
            free = _np.zeros((gh + 2, w), bool)
            free[1:-1, 1:-1] = ok
            free = free.ravel()
            begin = (j // gw + 1) * w + j % gw + 1
            late = int(q['v'] * 0.2 + 0.5)
            for _i in range(late):                             # still running on for 0.2 s
                n = begin + head[0] + head[1] * w
                if head == (0, 0) or not free[n]:
                    break
                begin = n
            limit, rate = None, 1.0
            if foes:
                hunt = free.copy()
                at = []
                for b in foes:
                    k = cell(*self._xy(b))
                    at += [k + a + e * w for a in (-1, 0, 1) for e in (-1, 0, 1)]
                at = _np.clip(_np.array(at), 0, free.size - 1)
                hunt[at] = True
                hunt[:w] = hunt[-w:] = hunt[::w] = hunt[w - 1::w] = False
                d = self._wave(hunt, w, at)
                d = _np.where(d < 0, 10 ** 6, d)
                gap = max(0.0, float(d[begin]) - late)         # the foes run on for 0.2 s too
                limit = d - late - min(1.3 * size, 0.5 * gap)
                if gap < 15 * size:                            # a foe is near: keep out of ways that end in a trap
                    b = max(1, int(0.5 * size + 0.5))
                    by, bx = divmod(begin, w)
                    yy2, xx2 = _np.mgrid[-b - 1:b + 2, -b - 1:b + 2]
                    rim = (_np.maximum(abs(yy2), abs(xx2)) == b + 1)
                    ry, rx = _np.clip(by + yy2, 0, gh + 1), _np.clip(bx + xx2, 0, w - 1)
                    shut = free.copy()
                    shut[(ry * w + rx)[~rim]] = False
                    ways = []
                    for side in (yy2 == -b - 1, yy2 == b + 1, xx2 == -b - 1, xx2 == b + 1):
                        n = _np.unique((ry * w + rx)[side])
                        n = n[free[n] & (limit[n] > b)]
                        if n.size:
                            ways.append((int((self._wave(shut, w, n, limit - b, rate) >= 0).sum()), n))
                    if ways:
                        most = max(k for k, _n in ways)
                        for k, n in ways:
                            if k < 0.35 * most:
                                free[n] = False
            dist = self._wave(free, w, [begin], limit, rate)
            if foes and dist.max() < size:                     # no safe way at all: run where the foes come last
                for limit in (d - late, d + 3 * size):
                    dist = self._wave(free, w, [begin], limit, rate)
                    if dist.max() >= size:
                        break
            best = None
            # what lies between here and begin is as good as collected
            ey, ex = begin // w - 0.5, begin % w - 0.5
            half = 0.45 * size + 0.5
            swept = lambda a, b: (min(x, ex) - half <= a) & (a <= max(x, ex) + half) & (min(y, ey) - half <= b) & (b <= max(y, ey) + half)
            keep = q.get('goal')                               # the last target, still there: no dithering between two
            if goals:
                off = _np.array([a + e * w for a in range(-r - 1, r + 2) for e in range(-r - 1, r + 2)])
                g = _np.array([cell(*self._xy(b)) for b in goals[:400]])
                D = _np.where(dist < 0, 10 ** 6, dist)
                every = D[_np.clip(g[:, None] + off[None], 0, D.size - 1)]
                d = every.min(1).astype(float)
                if len(goals) > 1:                             # already on it: the next one
                    d[swept(g % w - 0.5, g // w - 0.5)] += 5 * size
                    if keep:
                        d[_np.hypot(g % w - 0.5 - keep[0], g // w - 0.5 - keep[1]) < 0.5 * size] *= 0.6
                i = int(d.argmin())
                if d[i] < 5 * 10 ** 5:
                    best = int(_np.clip(g[i] + off[int(every[i].argmin())], 0, D.size - 1))
            if dots:
                D = _np.where(dist < 0, 10 ** 6, dist).reshape(gh + 2, w)[1:-1, 1:-1]
                D = _np.where(spot & ~swept(xx + 0.5, yy + 0.5), D, 10 ** 6)
                if keep:
                    D = _np.where(_np.hypot(xx + 0.5 - keep[0], yy + 0.5 - keep[1]) < 0.5 * size, 0.6 * D, D)
                i = int(D.argmin())
                if D.flat[i] < 5 * 10 ** 5 and (best is None or D.flat[i] < dist[best]):
                    best = (i // gw + 1) * w + i % gw + 1
            q['goal'] = (best % w - 0.5 + sx, best // w - 0.5 + sy) if best is not None else None
            if best is None and (foes or not (goals or dots)) and dist.max() > 0:
                if foes:                                       # no safe way to a goal: where the foes are latest
                    best = int(_np.where(dist < 0, -1e9, limit - dist + 0.1 * dist).argmax())
                else:                                          # explore: far away and not where we have been
                    aim = q['aim']
                    k = cell(aim[0] * c * 1000.0 / W, aim[1] * c * 1000.0 / H) if aim else -1
                    if not aim or t - aim[2] > 8 or q['still'] > 4 or dist[k] < 1.5 * size:
                        val = dist.reshape(gh + 2, w)[1:-1, 1:-1].astype(float)
                        for a, b in q['trail']:
                            val = _np.where(_np.hypot(xx - a, yy - b) < 5 * size, val * 0.8, val)
                        i = int(val.argmax())
                        q['aim'] = (i % gw + 0.5, i // gw + 0.5, t)
                        k = (i // gw + 1) * w + i % gw + 1
                    best = k
            if best is not None and dist[best] >= 0:
                plan = (dist, best, begin, j)
                if goals or dots or not foes:
                    break
            if best is not None:
                break
        q['plan'] = None
        if plan is None:
            return rest
        dist, at, begin, j = plan
        way, last = [], None                                   # back from the goal, straight on where possible
        while dist[at] > 0:
            for s_ in ([last] if last else []) + [1, -1, w, -w]:
                if dist[at - s_] == dist[at] - 1:
                    break
            way.append(s_)
            at, last = at - s_, s_
        way.reverse()
        legs, few = [], int(0.5 * size) + 1                      # [direction, cells], without the small jogs
        for s_ in way[:int(12 * size)]:
            if legs and legs[-1][0] == s_:
                legs[-1][1] += 1
            else:
                if len(legs) > 1 and legs[-1][1] < few:
                    legs.pop()
                    if legs[-1][0] == s_:
                        legs[-1][1] += 1
                        continue
                legs.append([s_, 1])
        if len(legs) > 1 and len(way) <= 12 * size and legs[-1][1] < few:
            legs.pop()                                         # the last bit to the exact pixel of the goal
        if len(legs) > 1 and legs[0][1] < few and q['still'] < 2 and head != (0, 0) and legs[0][0] != head[0] + head[1] * w:
            legs.pop(0)                                        # a pixel back or aside is no reason to turn round
        if q['still'] >= 2 and near.flat[j] > 0.8:             # caught on a corner: first to the middle of the free way
            dx, dy = j % gw + 0.5 - x, j // gw + 0.5 - y
            legs = [[(1 if dx > 0 else -1) if abs(dx) > abs(dy) else (w if dy > 0 else -w), 99]]
        elif not legs:
            legs = [[{(1, 0): 1, (-1, 0): -1, (0, 1): w, (0, -1): -w}.get(head), 99]]
        name = {-w: names[0], w: names[1], -1: names[2], 1: names[3]}
        line, left, plus = [], 0.45, '+' + fire if fire else ''
        for i, (s_, n) in enumerate(legs):                     # a turn: both keys for a moment around the corner
            k, k2 = name.get(s_), name.get(legs[i + 1][0]) if i + 1 < len(legs) else None
            last_ = n / max(q['v'], 4 * size)
            if not k:
                break
            if not k2 or last_ >= left:
                line.append(f'hold {k}{plus} {int(1000 * left)}')
                break
            if n >= few and last_ > 0.08:
                line.append(f'hold {k}{plus} {int(1000 * last_ - 40)}')
                last_ = 0.04
            line.append(f'hold {k}+{k2}{plus} {int(1000 * last_ + 40)}')
            left -= n / max(q['v'], 4 * size) + 0.04
            if left < 0.05:
                break
        return '; '.join(line) or rest

    def _things(self):
        """(mask, blobs) of everything that is not the background colour."""
        f = self._cur
        k = f[::3, ::3].reshape(-1, 3) >> 4
        code = (k[:, 0] << 8) | (k[:, 1] << 4) | k[:, 2]
        bg = _np.median(f[::3, ::3].reshape(-1, 3)[code == _np.bincount(code).argmax()], 0)
        mask = _np.abs(f - bg).max(-1) > 60
        return mask, ctl_blobs(mask, limit=60, min_n=2)

    @staticmethod
    def _bars(mask):
        """[(along, across, length, thickness)] of the straight bars along the rows of mask, by their own ends: a line
        or a panel a pixel away does not join them."""
        H, W = mask.shape
        e = _np.diff(_np.pad(mask, ((0, 0), (1, 1))).astype(_np.int8), axis=1)
        (r, a), b = _np.nonzero(e == 1), _np.nonzero(e == -1)[1]
        ok = (b - a >= 0.035 * W) & (b - a <= 0.4 * W)
        done, live = [], []
        for y, i, j in zip(r[ok].tolist(), a[ok].tolist(), b[ok].tolist()):
            k = next((k for k in live if k[3] == y - 1 and abs(k[0] - i) <= 2 and abs(k[1] - j) <= 2), None)
            if k:
                k[3] = y
            else:
                live = [k for k in live if k[3] >= y - 1] + [[i, j, y, y]]
                done.append(live[-1])
        return [((i + j) * 500.0 / W, (y0 + y1 + 1) * 500.0 / H, (j - i) * 1000.0 / W, (y1 - y0 + 1) * 1000.0 / H)
                for i, j, y0, y1 in done]

    def paddle(self, keys=('ArrowLeft', 'ArrowRight'), start='Space'):
        """Paddle and ball (pong, breakout): the whole controller. keys = (left, right) for a flat paddle, (up, down)
        for an upright one, by the names of the keys or a third entry 'v'. Finds the bar that answers the keys."""
        m, t = self.mem, self.t
        up = len(keys) > 2 or str(keys[0]).lower() in ('arrowup', 'w', 'q')     # an upright paddle
        q = m.setdefault('_pd', {'bars': [], 'v': 500.0, 'ball': [], 'seen': t, 'cmd': (0, 0.0), 'cmd0': (0, 0.0), 'old': [], 'n': 0})
        mask, blobs = self._things()
        if up:
            mask = mask.T                                      # from here on: a = along the paddle, c = across
        box = [((b.y, b.x, b.h, b.w) if up else (b.x, b.y, b.w, b.h)) for b in blobs]
        dt = t - q.get('t', -9.0)
        q['t'] = t
        # an answer starts at the next call: cmd0 ran since the last picture, cmd runs from now to the next one
        (way, ran), (way1, ran1) = q['cmd0'], q['cmd']
        q['cmd0'], q['cmd'] = q['cmd'], (0, 0.0)
        bars = [k for k in self._bars(mask) if 3 <= k[3] <= min(60, 0.5 * k[2])]
        pairs = sorted((abs(b[0] - k['a']) + 5 * abs(b[1] - k['c']), i, j) for i, k in enumerate(q['bars']) for j, b in enumerate(bars)
                       if abs(b[1] - k['c']) <= 8 and abs(b[2] - k['la']) < 12 and abs(b[0] - k['a']) < 40 + 1500 * min(dt, 0.4))
        used, hit = set(), set()
        for _d, i, j in pairs:                                 # every bar is one bar of the last picture
            if i in hit or j in used:
                continue
            hit.add(i)
            used.add(j)
            k, b = q['bars'][i], bars[j]
            if dt < 0.7 and way and k['t'] == t - dt:
                go = (b[0] - k['a']) * way
                k['ok'] = _clamp(k['ok'] + _clamp(go, -40, 60), -100, 1000)
                if ran > 0.15 and dt < 0.3 and go > 20:
                    q['v'] += 0.2 * (go / min(dt, ran) - q['v'])
            k.update(a=b[0], c=b[1], la=b[2], t=t)
        q['bars'] = [k for k in q['bars'] if t - k['t'] < 3 or k['ok'] > 60] + [
            {'a': b[0], 'c': b[1], 'la': b[2], 't': t, 'ok': 0.0} for j, b in enumerate(bars) if j not in used]
        mine = max(q['bars'], key=lambda k: k['ok'], default=None)
        if mine is not None and mine['ok'] < 50:
            mine = None
        small = [(a, c) for a, c, la, lc in box if max(la, lc) <= 45 and max(la, lc) <= 2.2 * min(la, lc) + 4]
        ball, h, fly = None, q['ball'], None
        if h and t - h[-1][0] < 0.7:                           # the ball: where it should be by now
            e = t - h[-1][0]
            va, vc = q.get('bv', (0.0, 0.0))
            ways = [(h[-1][1] + sa * va * e, h[-1][2] + sc * vc * e) for sa in (1, -1) for sc in (1, -1)]
            c = [(min(_math.hypot(a - x, b - y) + 15 * i for i, (x, y) in enumerate(ways)), a, b) for a, b in small
                 if all(_math.hypot(a - x, b - y) > 4 for x, y in q['old'])]              # what stays put is a net or a text
            if c and min(c)[0] < 40 + 0.4 * _math.hypot(va, vc) * e:
                ball = min(c)[1:]
        q['log'] = mine and {k: round(v, 1) for k, v in mine.items()}
        if ball is None and 0.05 < dt < 0.7:                   # or the small thing that moves
            c = []
            for a, b in small:
                if q['old'] and all(_math.hypot(a - x, b - y) > 12 for x, y in q['old']):
                    e, x, y = min((_math.hypot(a - x, b - y), x, y) for x, y in q['old'])
                    if e < 1500 * dt:
                        c.append((e, a, b, x, y))
            if c:
                _, a, b, x, y = min(c)
                ball, q['ball'] = (a, b), [(t - dt, x, y)]
                h = q['ball']
        q['old'] = small
        if ball:
            q['seen'] = t
            if h:
                e = max(0.05, t - h[-1][0])
                v = ((ball[0] - h[-1][1]) / e, (ball[1] - h[-1][2]) / e)
                o = q.get('bv')
                if o and len(h) > 1 and v[0] * o[0] > 0 and v[1] * o[1] > 0:      # no bounce: average it
                    v = (0.5 * v[0] + 0.5 * o[0], 0.5 * v[1] + 0.5 * o[1])
                elif o and len(h) > 1:                         # a bounce in between: the speed, with the new signs
                    v = tuple(_math.copysign(max(abs(i), abs(j)), i) for i, j in zip(v, o))
                q['bv'] = v
            q['ball'] = h[-6:] + [(t, *ball)]
        elif h and 'bv' in q and t - h[-1][0] < 0.9:           # out of sight (a net, a score, a paddle): it flies on
            e, (va, vc), (lo, hi) = t - h[-1][0], q['bv'], q.get('room', (0.0, 1000.0))
            span = max(50.0, hi - lo - 12)
            z = (h[-1][1] + va * e - lo - 6) % (2 * span)
            c = h[-1][2] + vc * e
            if 0 < c < 1000 and (mine is None or (c - mine['c']) * (h[-1][2] - mine['c']) > 0):
                ball = (lo + 6 + (z if z <= span else 2 * span - z), c)
                if z > span:
                    va = -va
                fly = (va, vc)
        if t - q['seen'] > 1.6:
            q['cmd'] = (0, 0.0)
            q['seen'] = t - 0.8
            return f'tap {start}'
        if mine is None:                                       # which bar is ours? move and see
            q['n'] += 1
            s_ = 1 if q['n'] % 6 < 3 else -1
            q['cmd'] = (s_, 0.2)
            return f'hold {keys[s_ > 0]} 250'
        at, size, face = mine['a'], mine['la'], mine['c']
        if mine['t'] < t and way and dt < 0.7:              # hidden (touches a wall): it went on moving
            at = mine['a'] = _clamp(at + way * q['v'] * min(dt, ran), size / 2, 1000 - size / 2)
        at = _clamp(at + way1 * q['v'] * min(0.2, ran1), size / 2, 1000 - size / 2)
        aim = None
        if ball and 'bv' in q:
            va, vc = fly or q['bv']
            H, W = mask.shape                                  # (across, along)
            lo, hi = 0.0, 1000.0
            y, x = int(_clamp(ball[1] * H / 1000.0, 0, H - 1)), int(_clamp(ball[0] * W / 1000.0, 0, W - 1))
            wall = mask[max(0, y - H // 16):y + H // 16 + 1].mean(0) > 0.9
            i = _np.nonzero(wall[:x])[0]
            lo = (i[-1] + 1) * 1000.0 / W if i.size else lo
            i = _np.nonzero(wall[x + 1:])[0]
            hi = (x + 1 + i[0]) * 1000.0 / W if i.size else hi
            if fly:
                lo, hi = q.get('room', (lo, hi))
            elif hi - lo > 300:
                q['room'] = (lo, hi)
            if (face - ball[1]) * vc > 0 and abs(vc) > 20:
                T = (face - ball[1]) / vc
                r = 6.0
                span = max(50.0, hi - lo - 2 * r)
                z = (ball[0] + va * T - lo - r) % (2 * span)
                aim = lo + r + (z if z <= span else 2 * span - z)
                if T > 1.2:                                    # far away: half way is near enough
                    aim = 0.6 * aim + 0.4 * (lo + hi) / 2
            else:
                aim = 0.7 * (lo + hi) / 2 + 0.3 * ball[0]
        if aim is None or abs(aim - at) < 0.12 * size:
            q['cmd'] = (0, 0.0)
            return 'wait 100'
        s_ = 1 if aim > at else -1
        ms = _clamp(abs(aim - at) / max(100.0, q['v']), 0.04, 0.45)
        q['cmd'] = (s_, ms)
        return f'hold {keys[s_ > 0]} {int(ms * 1000)}'

    def _runner(self, q, box, mask):
        """The runner's box: the one we were given, or, when that place stays empty, what stands still on the left while the world moves."""
        H, W = mask.shape
        if q.get('arg') != box:                                # a new box from the coach: try that one first
            q.update(arg=box, box=None, empty=0, still=[])
        if self.t - q['air'] < 1.3:                            # in the air: the place is empty as it should be
            return q['box'] or box
        x0, y0, x1, y1 = q['box'] or box
        part = mask[int(_clamp(y0 * H / 1000, 0, H - 1)):int(_clamp(y1 * H / 1000, 1, H)), int(_clamp(x0 * W / 1000, 0, W - 1)):int(_clamp(x1 * W / 1000, 1, W))]
        q['empty'] = q['empty'] + 1 if part.size == 0 or part.mean() < 0.1 else 0
        m = mask.copy()
        m[m.mean(1) > 0.5] = False                             # without the ground line
        now = [(b.x0, b.y0, b.x1, b.y1) for b in ctl_blobs(m, limit=60, min_n=4)
               if b.x < 450 and 35 < b.y1 - b.y0 < 400 and 12 < b.x1 - b.x0 < 250]
        still = []
        for b in now:
            n = max((k for o, k in q['still'] if max(abs(o[0] - b[0]), abs(o[2] - b[2])) < 14 and abs(o[3] - b[3]) < 14), default=0)
            still.append((b, n + 1))
        q['still'] = still
        if q['empty'] >= 4:
            k = [b for b, n in still if n >= 4]
            if k:
                q.update(box=max(k, key=lambda b: b[3]), empty=0, look=None, v=0.0, H=0.0, fit=0, old=None, h=[])
        return q['box'] or box

    def jump(self, box, key='Space', start='', hold=250):
        """Endless runner: the whole controller. box = (x0, y0, x1, y1) of the runner when it stands on the ground. Learns the
        speed and the jump, and jumps so that the obstacle passes under the middle of it."""
        m, t = self.mem, self.t
        q = m.setdefault('_jp', {'v': 0.0, 'T': 0.6, 'H': 0.0, 'h': [], 'old': None, 'air': -9.0, 'live': t, 'pend': None, 'fit': 0})
        x0, y0, x1, y1 = [float(k) for k in (box if not isinstance(box, Blob) else (box.x0, box.y0, box.x1, box.y1))]
        mask, _ = self._things()
        x0, y0, x1, y1 = self._runner(q, (x0, y0, x1, y1), mask)
        H, W = mask.shape
        rows = lambda a, b: slice(int(_clamp(a * H / 1000.0, 0, H - 1)), int(_clamp(b * H / 1000.0, 1, H)))
        tall = y1 - y0
        dt = t - q.get('t', -9.0)
        q['t'] = t
        if self._prev is not None and self._prev.shape == self._cur.shape and \
                (_np.abs(self._cur - self._prev).max(-1) > 40).sum() > 0.0008 * H * W:
            q['live'] = t
        elif t - q['live'] > 1.0:                              # nothing moves: a start or game-over screen
            q.update(live=t, old=None, air=-9.0, pend=None)
            return f'tap {start or key}'
        band = mask[rows(y0 + 0.1 * tall, y1 - 0.1 * tall)].copy()
        ahead = int(_clamp((x1 + 8) * W / 1000.0, 0, W - 1))
        band[band[:, ahead:].mean(1) > 0.5] = False            # the ground line
        full = band[:, :].sum(0) > max(1.0, 0.12 * band.shape[0])
        runs, i, join = [], ahead, max(2, int(0.25 * (x1 - x0) * W / 1000.0))
        while i < W:
            if not full[i]:
                i += 1
                continue
            e = i
            while e + 1 < W and full[e + 1:e + 1 + join].any():
                e += 1
            top = int(_np.nonzero(band[:, i:e + 1].any(1))[0][0]) * 1000.0 / H
            runs.append((i * 1000.0 / W, (e + 1) * 1000.0 / W, 0.9 * tall - top))       # left, right, height above the ground
            i = e + 1
        runs = [k for k in runs if k[1] - k[0] < 300]
        if q['old'] and 0.05 < dt < 0.7:                       # speed: how far the obstacles came since the last call
            d = [(o[0] - n[0]) / dt for n in runs for o in q['old'] if o[1] < 995 and n[1] < 995 and n[0] > x1 + 8
                 and abs((o[1] - o[0]) - (n[1] - n[0])) < 12 and 60 < (o[0] - n[0]) / dt < 2500]
            d = [k for k in d if not q['v'] or 0.7 * q['v'] < k < 1.5 * q['v']] or ([] if q['fit'] > 5 else d)
            if d:
                k = min(d, key=lambda k: abs(k - q['v'])) if q['v'] else min(d)
                q['v'] += (0.35 if q['v'] else 1.0) * (k - q['v'])
                q['fit'] += 1
        q['old'] = runs
        # the jump itself: how high the feet are above the ground
        a, b = int(x0 * W / 1000.0), max(int(x0 * W / 1000.0) + 1, int(x1 * W / 1000.0))
        r = rows(y0, y1 - 0.1 * tall)
        look = q.get('look')                                   # the runner's own outline, found again up in the air
        if look is None or look.shape != (r.stop - r.start, b - a):
            look = q['look'] = mask[r, a:b].copy()
        n, fits = max(1.0, float(look.sum())), []
        for k in range(0, r.start + look.shape[0] // 2, max(1, H // 150)):
            cut = min(look.shape[0], max(0, k - r.start))      # partly above the picture
            part = mask[max(0, r.start - k):r.stop - k, a:b]
            fits.append((float((part & look[cut:cut + part.shape[0]]).sum()) / n - 0.0002 * k, k))
        sure, k = max(fits)
        up = k * 1000.0 / H
        if t - q['air'] < 1.3 and q['air'] < t:
            if sure > 0.6:
                q['h'].append((t - q['air'], up))
            if up < 0.05 * tall and sure > 0.6 and t - q['air'] > 0.35:                   # landed: learn from it
                s_ = [(k, h) for k, h in q['h'] if h > 0.05 * tall]
                if len(s_) > 1:
                    best = None
                    for T in _np.arange(max(0.3, s_[-1][0]), t - q['air'] + 0.02, 0.03):
                        z = _np.array([4 * (k / T) * (1 - k / T) for k, _h in s_])
                        y = _np.array([h for _k, h in s_])
                        top = float((z * y).sum() / max(1e-6, (z * z).sum()))
                        e = float(_np.abs(top * z - y).sum())
                        if best is None or e < best[0]:
                            best = (e, float(T), top)
                    if best and best[0] < 0.25 * tall * len(s_):
                        q['T'] += 0.3 * (best[1] - q['T'])
                        q['H'] += (0.3 if q['H'] else 1.0) * (best[2] - q['H'])
                q['air'], q['h'] = -9.0, []
        elif q['air'] < t:
            q['h'] = []
        q['log'] = (round(q['v']), round(q['T'], 2), round(q['H']), round(up), round(sure, 2), [round(k[0]) for k in runs[:3]])
        if q['pend'] and t < q['pend'] + hold / 1000.0 - 0.2:  # keep the key down until the jump is complete
            left = q['pend'] + hold / 1000.0 - t - 0.2
            return f'hold {key} {int(max(0.02, left) * 1000)}' if q['pend'] <= t + 0.2 else f"wait {int((q['pend'] - t - 0.2) * 1000)}; hold {key} {hold}"
        q['pend'] = None
        v = q['v'] or 600.0
        for left, right, h in runs:
            tin, tout = (left - x1) / v, (right - x0) / v      # over the runner's place from tin to tout
            if tout < 0.2 or (q['air'] > 0 and tin < q['air'] + q['T'] - t):              # over it already
                continue
            go = (tin + tout) / 2 - q['T'] / 2                 # so that the top of the jump is in the middle
            free = q['T'] * _math.sqrt(max(0.05, 1 - h / max(q['H'], 1.3 * h, 1.0)))
            go = min(go, tin - (q['T'] - free) / 2 - 0.02)
            land = q['air'] + q['T'] + 0.03 if q['air'] > 0 else 0.0
            go = max(go, 0.2, land - t)
            if go < 0.42:
                q['pend'] = q['air'] = t + go
                w = int((go - 0.2) * 1000)
                return (f'wait {w}; ' if w > 15 else '') + f'hold {key} {hold}'
            break
        return 'wait 100'

    def _face(self, q, learn=None):
        """Remember how the player looks (learn = his blob, once the keys proved it is him), or find him by it: (x, y, w, h)."""
        f = self._cur
        H, W, _ = f.shape
        faces = q.setdefault('faces', [])
        g = _np.pad(f, ((1, 1), (1, 1), (0, 0)), 'edge').astype(_np.float32)                      # a little blurred, half size
        g = (g[:-2] + 2 * g[1:-1] + g[2:]) / 4
        g = ((g[:, :-2] + 2 * g[:, 1:-1] + g[:, 2:]) / 4)[::2, ::2]
        if learn is not None:
            w, h = max(8, min(28, int(learn.w * W / 1000))), max(8, min(28, int(learn.h * H / 1000)))
            sizes = q.setdefault('sizes', [])
            sizes.append((w, h))
            del sizes[:-15]
            mw, mh = sorted(k[0] for k in sizes)[len(sizes) // 2], sorted(k[1] for k in sizes)[len(sizes) // 2]
            if len(sizes) < 3 or abs(w - mw) > 2 or abs(h - mh) > 2:       # merged with something: not a good picture of him
                return None
            w, h = q.setdefault('size', (mw, mh))
            x, y = int(learn.x * W / 1000 - w / 2) // 2, int(learn.y * H / 1000 - h / 2) // 2
            if x < 0 or y < 0 or 2 * x + w > W or 2 * y + h > H:
                return None
            box = (slice(y, y + h // 2), slice(x, x + w // 2))
            a, on = g[box].copy(), (_np.abs(f - q['bg']).max(-1) > 45)[::2, ::2][box].astype(_np.float32)
            if on.sum() < 0.3 * on.size or any(_np.abs((k - a) * o[..., None]).sum() < 25 * 3 * o.sum() for k, o in faces):
                return None
            faces.append((a, on))
            del faces[:-6]
            return None
        best = None
        for i, (a, on) in enumerate(faces):                    # only his own pixels count, not the floor around him
            win = _np.lib.stride_tricks.sliding_window_view(g, a.shape[:2], axis=(0, 1))          # y, x, colour, h, w
            e = (_np.abs(win - a.transpose(2, 0, 1)) * on).sum((2, 3, 4)) / (3 * on.sum())
            y, x = _np.unravel_index(int(e.argmin()), e.shape)
            if best is None or e[y, x] < best[0]:
                h, w = a.shape[0] * 2, a.shape[1] * 2
                best = (e[y, x], (2 * x + w / 2) * 1000 / W, (2 * y + h / 2) * 1000 / H, w * 1000 / W, h * 1000 / H, i)
        q['err'] = round(float(best[0]), 1) if best is not None else None
        return best[1:] if best is not None and best[0] < 26 else None       # x, y, w, h, which look

    def _foes(self, hint, keys):
        """(player, foes, bullets) = the things that are not scenery: against a plain background everything that is not static, else
        what differs from the picture of the last seconds. Our own bullets (small, flying away)
        are left out. keys = the direction held during the last step, hint = where the player should be."""
        m, t, f = self.mem, self.t, self._cur
        q = m.setdefault('_fo', {'bg': None, 'old': [], 't': -9.0})
        H, W, _ = f.shape
        if (q['bg'] is None or q['bg'].shape != f.shape or (_np.abs(f - q['bg']).max(-1) > 45).mean() > 0.4
                or (_np.abs(f - q['last']).max(-1) > 20).mean() > 0.15):
            q.update(bg=f.copy(), last=f, since=_np.full((H, W), t, _np.float32), room=t, hole=None, old=[])       # a new room or a cut
        elif t - q['room'] < 1.0:
            q['bg'] = f.copy()                                 # still fading in
        still = _np.abs(f - q['last']).max(-1) <= 20
        q['since'][~still] = t
        q['last'] = f
        # stood there for 3 s: scenery now. Sooner in a new room: what moved away since the first picture left a ghost there
        old = t - q['since'] > (0.7 if t - q['room'] < 5.0 else 3.0)
        q['bg'][old] = f[old]
        k = f[::3, ::3].reshape(-1, 3) >> 4
        n = _np.bincount((k[:, 0] << 8) | (k[:, 1] << 4) | k[:, 2])
        plain = n.max() > 0.55 * len(k)
        if plain:
            mask = self._things()[0]
            if self._static is not None:
                mask = mask & ~self._static
        else:
            mask = _np.abs(f - q['bg']).max(-1) > 45
        blobs = [b for b in ctl_blobs(mask, limit=60, min_n=3, img=f) if max(b.w, b.h) < 300]
        big = sum(max(b.w, b.h) >= 20 for b in blobs)
        if plain or big - q.get('big', big) < 5:
            q['big'], q['many'] = big, 0
        else:
            q['many'] += 1                                     # not only a flash
        if q['many'] >= 2:                                     # many new things at once: another room that looks alike
            q.update(big=0, many=0, bg=f.copy(), since=_np.full((H, W), t, _np.float32), room=t, hole=None, old=[])
            blobs = []
        # follow every thing from picture to picture; the one that goes where the keys say is the player
        dt, now, (kx, ky) = t - q['t'], [], keys
        ok = 0.05 < dt < 0.5
        pairs = sorted((_math.hypot(o['x'] - b.x, o['y'] - b.y) + 2 * abs(o['s'] - max(b.w, b.h)), i, j)
                       for i, o in enumerate(q['old']) for j, b in enumerate(blobs)) if ok else []
        was, taken = {}, set()
        for e, i, j in pairs:
            if e > 260:
                break
            if i not in taken and j not in was:
                taken.add(i)
                was[j] = q['old'][i]
        for j, b in enumerate(blobs):
            o = was.get(j)
            k = {'x': b.x, 'y': b.y, 's': max(b.w, b.h), 'me': o['me'] if o else 0.0, 'v': (0.0, 0.0), 'b': b, 'n': o['n'] + 1 if o else 0}
            if o:
                dx, dy = b.x - o['x'], b.y - o['y']
                k['v'] = (dx / dt, dy / dt)
                far = _math.hypot(dx, dy)
                if (kx or ky) and far > 5:
                    k['me'] = 0.9 * k['me'] + (dx * kx + dy * ky) / far / _math.hypot(kx, ky)
                elif kx or ky:
                    k['me'] = 0.9 * k['me'] - 0.1              # maybe it only stands at a wall
                elif far > 12:
                    k['me'] -= 0.5                             # moves without a key
            now.append(k)
        for i, o in enumerate(q['old']):                       # hidden for a moment: remember the player
            if i not in taken and o['me'] > 2.5 and t - o.get('t', q['t']) < 1.5:
                now.append(dict(o, v=(0.0, 0.0), t=o.get('t', q['t'])))
        q['old'], q['t'] = now, t
        best = max(now, key=lambda k: k['me'], default=None)
        if best is not None and best['me'] > 5 and best['n'] > 5 and best['v'] != (0.0, 0.0):
            self._face(q, best['b'])
        k = self._face(q) if q.get('faces') else None
        if k:
            x, y, w, h, i = k
            z = q.setdefault('fixed', [x, y, 0])
            if abs(z[0] - x) + abs(z[1] - y) > 6:
                z[:] = [x, y, 0]
            elif kx or ky:
                z[2] += 1
                if z[2] > 7:                                   # he walks and this stays: a piece of scenery, not his look
                    del q['faces'][i]
                    z[:] = [0, 0, 0]
                    k = None
        if k:
            if best is None or best['me'] <= 2.5 or abs(best['x'] - x) > w or abs(best['y'] - y) > h:       # lost him: by his looks
                hint = Blob(int(x), int(y), int(w), int(h), int(w * h), int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2))
                for o in now:
                    o['me'] = min(o['me'], 2.0)
                near = [o for o in now if abs(o['x'] - x) < 0.6 * w and abs(o['y'] - y) < 0.6 * h and max(o['b'].w, o['b'].h) < 1.8 * max(w, h)]
                best = min(near, key=lambda o: abs(o['x'] - x) + abs(o['y'] - y), default=None)
                if best is not None:
                    best['me'] = 2.6
        me = best['b'] if best is not None and best['me'] > (1.6 if t - q['room'] < 4.0 else 2.5) else None
        if me is None:
            me = hint
        else:
            me = Blob(best['x'], best['y'], me.w, me.h, me.n, me.x0, me.y0, me.x1, me.y1, *me.rgb)
        size = float(_clamp(max(me.w, me.h), 15, 120))
        if t - q['room'] < 1.0 or q['hole'] is None:
            q['hole'] = (me.x, me.y, size)
        elif q['hole']:
            x, y, k = q['hole']
            if max(abs(me.x - x), abs(me.y - y)) > k + 0.6 * size:
                box = (slice(int(max(0, y - k) * H / 1000), int((y + k) * H / 1000) + 1), slice(int(max(0, x - k) * W / 1000), int((x + k) * W / 1000) + 1))
                q['bg'][box] = f[box]
                q['hole'] = ()
        out, shots = [], []
        for k in now:
            b, v = k['b'], k['v']
            if abs(b.x - me.x) < 0.5 * size + b.w / 2 and abs(b.y - me.y) < 0.5 * size + b.h / 2:
                continue
            if max(b.w, b.h) >= max(14, 0.45 * size) and min(b.w, b.h) >= 0.2 * size and k['n'] > 0:
                out.append((b, v))
            elif v[0] * (me.x - b.x) + v[1] * (me.y - b.y) > 0.5 * _math.hypot(*v) * self.dist(b, me) and _math.hypot(*v) > 60:
                shots.append(b)                                # it comes at us
        q['log'] = (me is hint, round(best['me'], 1) if best else None, me, len(out), len(shots))
        return me, out, shots

    def shoot(self, p, foes=None, move='wasd', aim='mouse', exits=(), goal=None, start='Enter'):
        """Shooter, arena or dungeon rooms: the whole line. p = the player. foes = list of blobs, None = finds them itself.
        aim = 'mouse', 'arrows' (four keys that shoot) or the fire key of a hero who shoots where he walks. exits = points of
        the doors: with nobody left it walks through them, one after the other. start = the key that starts (again): pressed
        when the player has not answered the keys for a while."""
        m, t = self.mem, self.t
        q = m.setdefault('_sh', {'p': None, 'quiet': t, 'way': None, 'aim': None, 'tried': {}, 'room': None})
        if isinstance(p, Blob):
            q['p'] = (t, p)
        elif q['p'] and t - q['p'][0] < 2.0:
            p = q['p'][1]                                      # hidden for a moment: where we saw it last
        else:
            p = Blob(500, 500, 40, 40, 100, 480, 480, 520, 520)
        ran = q.get('sent', '') if q.get('at', t) < t else ''
        q['ran'], q['sent'], q['at'] = ran, '', t
        p, auto, shots = self._foes(p, ctl_keys_dir(q.pop('ran0', '')) or (0.0, 0.0))
        q['ran0'] = ran
        # walking speed along x and y (units per second), learned from what the keys did
        spd, kd = q.setdefault('spd', [200.0, 300.0]), ctl_keys_dir(q.get('ran1', '')) or (0.0, 0.0)
        q['ran1'] = ran if q.get('full', True) else ''
        best = max(self.mem['_fo']['old'], key=lambda k: k['me'], default=None)
        if best is not None and best['me'] > 2.5:
            for i in (0, 1):
                u = best['v'][i] * kd[i]
                if kd[i] and u > 60:
                    spd[i] += 0.3 * (abs(best['v'][i]) - spd[i])
        now = ctl_keys_dir(ran) or (0.0, 0.0)
        part = q.get('part', 0.2)
        q['run'] = [(1 if c > 0.1 else -1 if c < -0.1 else 0) * part for c in now]
        q['p'] = (t, p)
        size = float(_clamp(max(p.w, p.h), 15, 120))
        if best is not None and best['me'] > 2.5 and best['v'] != (0.0, 0.0) or 'alive' not in q:
            q['alive'] = t
        if start and t - q['alive'] > 5.0:                     # title screen, game over
            q['alive'] = t - 3.0
            return f'tap {start}'
        line = self._fight(q, p, size, auto, shots, foes, move, aim, exits, goal)
        q['sent'] = ' '.join(k for k in _re.split(r'[ +]', line) if k in self._KEYSETS.get(move, ()) or (not isinstance(move, str) and k in move))
        n = _re.search(r' (\d+)$', line) if 'Mouse' not in line else None
        q['part'] = min(0.2, int(n.group(1)) / 1000.0) if n else 0.2
        q['full'] = q['part'] >= 0.2
        return line

    def _door(self, e):
        """How much the picture at the side of the screen near e differs from the wall left and right of it (0 = plain wall)."""
        f, (x, y) = self._cur, e
        H, W, _ = f.shape
        flat = min(y, 999 - y) < min(x, 999 - x)               # a door in the top or bottom wall
        def strip(k):
            if flat:
                a, b = (0, 70) if y < 500 else (930, 1000)
                box = f[a * H // 1000:b * H // 1000, max(0, int((x + k - 35) * W / 1000)):int((x + k + 35) * W / 1000)]
            else:
                a, b = (0, 60) if x < 500 else (940, 1000)
                box = f[max(0, int((y + k - 50) * H / 1000)):int((y + k + 50) * H / 1000), a * W // 1000:b * W // 1000]
            return _np.percentile(box.reshape(-1, 3), (10, 50, 93), axis=0) if box.size else None       # dark, middle, bright
        a, sides = strip(0), [k for k in (strip(-220), strip(220)) if k is not None]
        return min((float(_np.abs(a - k).max()) for k in sides), default=99.0) if a is not None else 99.0

    def _fight(self, q, p, size, auto, shots, foes, move, aim, exits, goal):
        m, t = self.mem, self.t
        up, down, left, right = self._KEYSETS.get(move, self._KEYSETS['wasd']) if isinstance(move, str) else move
        if foes is None:
            foes = auto
        else:
            foes = [(b, (0.0, 0.0)) for b in foes if isinstance(b, Blob) and self.dist(b, p) > 0.4 * size]
            for i, (b, _v) in enumerate(foes):                 # their speed, if we follow the same thing
                near = [v for a, v in auto if self.dist(a, b) < 25]
                foes[i] = (b, near[0] if near else (0.0, 0.0))
        room = m['_fo']['room']
        if room != q['room']:
            here = q.setdefault('here', (0, 0))
            if q['way'] and self.dist(q.get('seen', (500, 500)), q['way'][0]) < 260:       # through a door: the room next to it
                x, y = q['way'][0]
                a, b = min(((y, (0, -1)), (999 - y, (0, 1)), (x, (-1, 0)), (999 - x, (1, 0))))[1]
                q['here'] = here = (here[0] + a, here[1] + b)
                q['back'] = (999 - x, 999 - y)
                e = min(exits or [q['back']], key=lambda e: self.dist(e, q['back']))
                q['tried'].setdefault((here, tuple(e)), 1)     # where we came from: last
            q.update(room=room, way=None, quiet=t, dull=[], shot=[])
        q['seen'] = (p.x, p.y)
        foes = [k for k in foes if all(self.dist(k[0], e) > 60 for e in q['dull'])]
        avoid = [b for b, _v in foes] + shots
        dirs = {(0, -1): up, (0, 1): down, (-1, 0): left, (1, 0): right}
        if foes:
            q['quiet'] = t
            last = q['aim']
            f, v = min(foes, key=lambda k: self.dist(k[0], p) - (80 if last and self.dist(k[0], last) < 80 else 0))
            q['aim'] = (f.x, f.y)
            k = next((k for k in q['shot'] if self.dist(f, k) < 45), None)
            if k is None:
                q['shot'].append([f.x, f.y, 0])
            else:
                k[2] += 1
                if k[2] > 25:                                  # shot at it for 5 s and it is still there: not a foe
                    q['dull'].append((k[0], k[1]))
            far = self.dist(f, p)
            T = 0.25 + far / 1100.0
            s_ = min(1.0, 500.0 / (_math.hypot(*v) + 1e-6))
            x, y = _clamp(f.x + s_ * v[0] * T, 5, 994), _clamp(f.y + s_ * v[1] * T, 5, 994)
            dx, dy = x - p.x, y - p.y
            if aim == 'mouse':
                k = self.steer(p, goal or (500, 500), avoid, keys=move)
                return f"hold {k + '+' if k else ''}Mouse {int(x)} {int(y)}"
            if aim == 'arrows':
                D = _clamp(far, 180, 330)
                spots = [(x - D, y), (x + D, y), (x, y - D), (x, y + D)]
                spots = [k for k in spots if 90 < k[0] < 910 and 90 < k[1] < 910] or [(500, 500)]
                k = self.steer(p, min(spots, key=lambda k: self.dist(k, p)), avoid, keys=move, margin=110)
                a = ('ArrowRight' if dx > 0 else 'ArrowLeft') if abs(dx) > abs(dy) else ('ArrowDown' if dy > 0 else 'ArrowUp')
                return f"hold {k + '+' if k else ''}{a}"
            wide = 0.4 * (max(f.w, f.h) + size)                # he shoots where he walks: get in line, then at them
            if min(abs(dx), abs(dy)) < wide or abs(abs(dx) - abs(dy)) < wide:
                a, b = (0 if abs(dx) < wide else (1 if dx > 0 else -1)), (0 if abs(dy) < wide else (1 if dy > 0 else -1))
            elif abs(dx) < abs(dy):
                a, b = (1 if dx > 0 else -1), 0
            else:
                a, b = 0, (1 if dy > 0 else -1)
            k = '+'.join(k for k in (dirs.get((a, 0)) if a else None, dirs.get((0, b)) if b else None) if k)
            return f"hold {k + '+' if k else ''}{aim}"
        q['aim'] = None
        exits = [k for k in exits or [] if len(k) == 2]
        if not exits or t - q['quiet'] < 0.8:
            k = self.steer(p, goal or (500, 500), avoid, keys=move)
            return f'hold {k}' if k else 'wait 100'
        if q['way'] is not None and (abs(p.x - q['stand'][1]) > 12 or abs(p.y - q['stand'][2]) > 12):
            q['stand'] = (t, p.x, p.y)
        if q['way'] is None or t - q['way'][1] > 10.0 or t - q['stand'][0] > 1.3:          # no door there, or something in the way
            key = lambda e: (q.get('here', (0, 0)), tuple(e))
            for e in exits:
                if key(e) not in q['tried'] and self._door(e) < 7.5:
                    q['tried'][key(e)] = 2                     # looks like plain wall: later
            e = min(exits, key=lambda e: (q['tried'].get(key(e), 0), self.dist(e, p)))      # the door tried least, then the nearest
            q['way'], q['stand'] = (tuple(e), t), (t, p.x, p.y)
            q['tried'][key(e)] = q['tried'].get(key(e), 0) + 1
        x, y = q['way'][0]
        side = min(((y, (0, -1)), (999 - y, (0, 1)), (x, (-1, 0)), (999 - x, (1, 0))))[1]
        # where he will be when this answer starts: the last answer is running until then (what we see is the one before)
        ax = 0 if side[0] == 0 else 1
        far, sp = (x - p.x, y - p.y)[ax], q['spd'][ax]
        far -= sp * q['run'][ax]
        ms = abs(far) / sp * 1000
        if abs(far) > 14:                                      # first in line with its middle
            k = dirs[((1 if far > 0 else -1), 0) if ax == 0 else (0, (1 if far > 0 else -1))]
            return f'hold {k} {int(max(30, ms))}' if ms < 200 else f'hold {k}'
        return f'hold {dirs[side]}'
