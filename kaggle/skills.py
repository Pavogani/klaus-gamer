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
