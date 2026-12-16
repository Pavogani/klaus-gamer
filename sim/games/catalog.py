"""Six small stand-in games across genres the competition names.

These are original, simple games written for local testing. They are a proxy for
the 28 hidden games, not copies of any real game.
"""
from __future__ import annotations

from collections import deque

from ..protocol import Action
from .base import H, W, Game

JUMP_KEYS = {"Space", "ArrowUp", "w", "W"}
FIRE_KEYS = {"Space", "z", "Z"}


def _left(fi):
    return bool(fi.keys_down & {"ArrowLeft", "a", "A"})


def _right(fi):
    return bool(fi.keys_down & {"ArrowRight", "d", "D"})


# --------------------------------------------------------------------------- runner
class Runner(Game):
    game_id, title, genre = "dash_runner", "Dash Runner", "platformer"
    description = "Run as far as you can. Jump over the red blocks and grab yellow coins."
    controls = "Space or ArrowUp to jump."
    bg = (25, 30, 60)
    GROUND = 400

    def reset(self):
        self.py, self.vy = self.GROUND - 40, 0.0
        self.speed = 8.0
        self.dist = 0.0
        self.coins = 0
        self.obstacles = []     # [x, w, h]
        self.coin_list = []     # [x, y]
        self.next_gap = 40

    def on_ground(self):
        return self.py >= self.GROUND - 40 - 0.5

    def update(self, fi):
        if fi.pressed & JUMP_KEYS and self.on_ground():
            self.vy = -16.0
        self.vy += 1.2
        self.py = min(self.GROUND - 40, self.py + self.vy)
        if self.on_ground():
            self.vy = 0.0
        self.speed = min(16.0, 8.0 + self.dist / 3000)
        self.dist += self.speed
        self.next_gap -= 1
        if self.next_gap <= 0:
            self.obstacles.append([W, self.rng.randint(20, 40), self.rng.randint(25, 45)])
            if self.rng.random() < 0.5:
                self.coin_list.append([W + 60, self.GROUND - self.rng.randint(90, 150)])
            self.next_gap = self.rng.randint(30, 55)
        for o in self.obstacles:
            o[0] -= self.speed
        for c in self.coin_list:
            c[0] -= self.speed
        self.obstacles = [o for o in self.obstacles if o[0] + o[1] > 0]
        px0, px1, py1 = 100, 130, self.py + 40
        for o in self.obstacles:
            if px1 > o[0] and px0 < o[0] + o[1] and py1 > self.GROUND - o[2]:
                self.end_episode()
        kept = []
        for c in self.coin_list:
            if abs(c[0] - 115) < 25 and abs(c[1] - (self.py + 20)) < 30:
                self.coins += 1
            elif c[0] > -20:
                kept.append(c)
        self.coin_list = kept
        self.value = self.dist / 100 + self.coins * 10

    def draw(self, d):
        d.rectangle((0, self.GROUND, W, H), fill=(60, 140, 60))
        d.rectangle((100, self.py, 130, self.py + 40), fill=(80, 200, 255))
        for x, w, h in self.obstacles:
            d.rectangle((x, self.GROUND - h, x + w, self.GROUND), fill=(220, 50, 50))
        for x, y in self.coin_list:
            d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=(250, 220, 40))

    def oracle(self):
        # The reply lands 4 frames after this observation, so aim ahead.
        for x, w, h in self.obstacles:
            if x + w > 100:
                frames_to_reach = (x - 130) / self.speed - 4
                if 4 <= frames_to_reach <= 9 and self.on_ground():
                    return Action("press_key", {"key": "Space", "duration_ms": 50})
                break
        return Action("skip", {})


# --------------------------------------------------------------------------- shooter
class Shooter(Game):
    game_id, title, genre = "star_guard", "Star Guard", "shooter"
    description = "Shoot the falling invaders before they reach the ground. You have 3 lives."
    controls = "ArrowLeft / ArrowRight to move, Space to fire."
    bg = (5, 5, 20)

    def reset(self):
        self.x = W / 2
        self.lives = 3
        self.cool = 0
        self.bullets = []   # [x, y]
        self.enemies = []   # [x, y, vy]
        self.kills = 0
        self.spawn = 20

    def update(self, fi):
        if _left(fi):
            self.x -= 10
        if _right(fi):
            self.x += 10
        self.x = max(20, min(W - 20, self.x))
        self.cool -= 1
        if fi.keys_down & FIRE_KEYS and self.cool <= 0:
            self.bullets.append([self.x, 430])
            self.cool = 5
        for b in self.bullets:
            b[1] -= 18
        self.bullets = [b for b in self.bullets if b[1] > 0]
        self.spawn -= 1
        if self.spawn <= 0:
            self.enemies.append([self.rng.randint(30, W - 30), 40, self.rng.uniform(1.5, 3.0 + self.kills / 40)])
            self.spawn = max(10, 35 - self.kills // 4)
        for e in self.enemies:
            e[1] += e[2]
        alive = []
        for e in self.enemies:
            hit = any(abs(b[0] - e[0]) < 22 and abs(b[1] - e[1]) < 22 for b in self.bullets)
            if hit:
                self.kills += 1
                self.bullets = [b for b in self.bullets if not (abs(b[0] - e[0]) < 22 and abs(b[1] - e[1]) < 22)]
            elif e[1] > 440:
                self.lives -= 1
            else:
                alive.append(e)
        self.enemies = alive
        self.value = self.kills * 10
        if self.lives <= 0:
            self.end_episode()

    def draw(self, d):
        d.polygon([(self.x, 420), (self.x - 18, 455), (self.x + 18, 455)], fill=(90, 220, 120))
        for b in self.bullets:
            d.rectangle((b[0] - 2, b[1] - 8, b[0] + 2, b[1]), fill=(255, 255, 160))
        for e in self.enemies:
            d.rectangle((e[0] - 16, e[1] - 12, e[0] + 16, e[1] + 12), fill=(230, 80, 200))
        for i in range(self.lives):
            d.rectangle((W - 30 - i * 24, 12, W - 14 - i * 24, 28), fill=(90, 220, 120))

    def oracle(self):
        if not self.enemies:
            return Action("hold_keys", {"keys": ["Space"], "duration_ms": 200})
        target = max(self.enemies, key=lambda e: e[1])
        dx = target[0] - self.x
        keys = ["Space"]
        if dx < -8:
            keys.append("ArrowLeft")
        elif dx > 8:
            keys.append("ArrowRight")
        return Action("hold_keys", {"keys": keys, "duration_ms": 200})


# --------------------------------------------------------------------------- lanes
class Lanes(Game):
    game_id, title, genre = "lane_racer", "Lane Racer", "racing"
    description = "Drive as far as you can without hitting the trucks ahead."
    controls = "ArrowLeft / ArrowRight to change lane."
    bg = (50, 50, 55)
    LANES = (213, 320, 427)

    def reset(self):
        self.lane = 1
        self.dist = 0.0
        self.speed = 9.0
        self.trucks = []   # [lane, y]
        self.spawn = 15

    def update(self, fi):
        if fi.pressed & {"ArrowLeft", "a", "A"}:
            self.lane = max(0, self.lane - 1)
        if fi.pressed & {"ArrowRight", "d", "D"}:
            self.lane = min(2, self.lane + 1)
        self.speed = min(16.0, 7.0 + self.dist / 5000)
        self.dist += self.speed
        self.spawn -= 1
        if self.spawn <= 0:
            lane = self.rng.randrange(3)
            self.trucks.append([lane, -60])
            if self.rng.random() < 0.3:
                self.trucks.append([(lane + self.rng.choice((1, 2))) % 3, -60])
            self.spawn = self.rng.randint(16, 28)
        for t in self.trucks:
            t[1] += self.speed
        self.trucks = [t for t in self.trucks if t[1] < H + 60]
        for lane, y in self.trucks:
            if lane == self.lane and y + 50 > 380 and y < 440:
                self.end_episode()
        self.value = self.dist / 100

    def draw(self, d):
        d.rectangle((160, 0, 480, H), fill=(80, 80, 85))
        for x in (266, 373):
            for y in range(int(self.dist) % 60 - 60, H, 60):
                d.rectangle((x - 3, y, x + 3, y + 30), fill=(230, 230, 230))
        for lane, y in self.trucks:
            x = self.LANES[lane]
            d.rectangle((x - 30, y, x + 30, y + 50), fill=(240, 160, 40))
        x = self.LANES[self.lane]
        d.rectangle((x - 22, 380, x + 22, 440), fill=(50, 120, 255))

    def oracle(self):
        def clear(lane):
            # gap between a truck's bottom edge and the car's top edge
            gaps = [330 - y for l, y in self.trucks if l == lane and y < 440]
            return min(gaps, default=999)
        # Only adjacent lanes are reachable in one move; the reply lands 4 frames late.
        reach = [l for l in (self.lane - 1, self.lane, self.lane + 1) if 0 <= l <= 2]
        best = max(reach, key=lambda l: (min(clear(l), 400), -abs(l - self.lane)))
        if clear(self.lane) > self.speed * 12 or clear(self.lane) >= clear(best):
            return Action("skip", {})
        key = "ArrowLeft" if best < self.lane else "ArrowRight"
        return Action("press_key", {"key": key, "duration_ms": 50})


# --------------------------------------------------------------------------- whack
class Whack(Game):
    game_id, title, genre = "pop_targets", "Pop Targets", "clicker"
    description = "Click the targets before they disappear. Each one is a point."
    controls = "Mouse click."
    bg = (240, 236, 220)

    def reset(self):
        self.targets = []   # [x, y, ttl]
        self.hits = 0
        self.spawn = 5

    def update(self, fi):
        self.spawn -= 1
        if self.spawn <= 0:
            self.targets.append([self.rng.randint(60, W - 60), self.rng.randint(80, H - 50), 30])
            self.spawn = self.rng.randint(6, 14)
        for t in self.targets:
            t[2] -= 1
        for cx, cy in fi.clicks:
            for t in self.targets:
                if (t[0] - cx) ** 2 + (t[1] - cy) ** 2 <= 28 ** 2 and t[2] > 0:
                    t[2] = 0
                    self.hits += 1
                    break
        self.targets = [t for t in self.targets if t[2] > 0]
        self.value = self.hits

    def draw(self, d):
        for x, y, ttl in self.targets:
            d.ellipse((x - 26, y - 26, x + 26, y + 26), fill=(220, 40, 40))
            d.ellipse((x - 12, y - 12, x + 12, y + 12), fill=(255, 255, 255))

    def render(self):
        img = super().render()
        # dark score text on the light background
        from PIL import ImageDraw
        from .base import _FONT
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, 220, 40), fill=self.bg)
        d.text((12, 8), f"SCORE {int(self.value)}", fill=(30, 30, 30), font=_FONT)
        return img

    def oracle(self):
        if not self.targets:
            return Action("skip", {})
        t = max(self.targets, key=lambda t: -t[2])
        steps = []
        for o in [t] + [o for o in self.targets if o is not t]:
            at = {"keys": [], "x": int(o[0]), "y": int(o[1])}
            steps.append({**at, "buttons": ["left"], "duration_ms": 50})
            steps.append({**at, "buttons": [], "duration_ms": 50})
        return Action("sequence", {"steps": steps})


# --------------------------------------------------------------------------- gems
class Gems(Game):
    game_id, title, genre = "gem_maze", "Gem Maze", "maze"
    description = "Collect gems in the maze and avoid the purple ghost."
    controls = "Arrow keys to move."
    bg = (15, 15, 15)
    CW, CH = 16, 11
    CELL = 40

    def reset(self):
        self.walls = set()
        for _ in range(30):
            self.walls.add((self.rng.randrange(self.CW), self.rng.randrange(1, self.CH)))
        self.walls.discard((1, 1))
        self.p = (1, 1)
        self.g = (self.CW - 2, self.CH - 2)
        self.walls.discard(self.g)
        self.gems = set()
        self.score_gems = 0
        self.move_cd = 0
        self.ghost_cd = 0
        for _ in range(5):
            self._add_gem()

    def _free(self, c):
        return 0 <= c[0] < self.CW and 1 <= c[1] < self.CH and c not in self.walls

    def _add_gem(self):
        for _ in range(100):
            c = (self.rng.randrange(self.CW), self.rng.randrange(1, self.CH))
            if self._free(c) and c != self.p and c not in self.gems:
                self.gems.add(c)
                return

    def update(self, fi):
        self.move_cd -= 1
        dirs = {"ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1)}
        held = [k for k in dirs if k in fi.keys_down]
        if held and (self.move_cd <= 0 or fi.pressed & set(dirs)):
            dx, dy = dirs[held[0]]
            n = (self.p[0] + dx, self.p[1] + dy)
            if self._free(n):
                self.p = n
            self.move_cd = 3
        if self.p in self.gems:
            self.gems.discard(self.p)
            self.score_gems += 1
            self._add_gem()
        self.ghost_cd -= 1
        if self.ghost_cd <= 0:
            self.ghost_cd = 7
            opts = [(self.g[0] + dx, self.g[1] + dy) for dx, dy in dirs.values()]
            opts = [o for o in opts if self._free(o)]
            if opts:
                if self.rng.random() < 0.45:
                    opts.sort(key=lambda o: abs(o[0] - self.p[0]) + abs(o[1] - self.p[1]))
                    self.g = opts[0]
                else:
                    self.g = self.rng.choice(opts)
        if self.g == self.p:
            self.end_episode()
        self.value = self.score_gems

    def draw(self, d):
        c = self.CELL
        for (x, y) in self.walls:
            d.rectangle((x * c, y * c, x * c + c - 1, y * c + c - 1), fill=(70, 70, 160))
        for (x, y) in self.gems:
            d.polygon([(x * c + 20, y * c + 6), (x * c + 34, y * c + 20), (x * c + 20, y * c + 34),
                       (x * c + 6, y * c + 20)], fill=(60, 240, 200))
        x, y = self.p
        d.ellipse((x * c + 5, y * c + 5, x * c + 35, y * c + 35), fill=(255, 230, 60))
        x, y = self.g
        d.rectangle((x * c + 6, y * c + 6, x * c + 34, y * c + 34), fill=(180, 60, 220))

    def oracle(self):
        dirs = {"ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1)}
        danger = {self.g}
        for dx, dy in dirs.values():
            n1 = (self.g[0] + dx, self.g[1] + dy)
            danger.add(n1)
            for ex, ey in dirs.values():
                danger.add((n1[0] + ex, n1[1] + ey))
        danger.discard(self.p)
        q, seen = deque([(self.p, None)]), {self.p}
        while q:
            cell, first = q.popleft()
            if cell in self.gems and first:
                return Action("press_key", {"key": first, "duration_ms": 100})
            for k, (dx, dy) in dirs.items():
                n = (cell[0] + dx, cell[1] + dy)
                if self._free(n) and n not in seen and n not in danger:
                    seen.add(n)
                    q.append((n, first or k))
        return Action("skip", {})


# --------------------------------------------------------------------------- odd tile
class OddTile(Game):
    game_id, title, genre = "odd_tile", "Odd Tile", "puzzle"
    description = "One tile is a slightly different color. Click it to advance. Wrong clicks cost a life."
    controls = "Mouse click."
    bg = (245, 245, 245)

    def reset(self):
        self.level = 0
        self.lives = 3
        self._new_board()

    def _new_board(self):
        self.n = min(8, 3 + self.level // 2)
        base = [self.rng.randint(60, 200) for _ in range(3)]
        delta = max(10, 60 - self.level * 3)
        odd = list(base)
        ch = self.rng.randrange(3)
        odd[ch] = odd[ch] + delta if odd[ch] < 128 else odd[ch] - delta
        self.base, self.odd = tuple(base), tuple(odd)
        self.odd_cell = (self.rng.randrange(self.n), self.rng.randrange(self.n))
        self.size = 400 // self.n
        self.x0 = (W - self.size * self.n) // 2
        self.y0 = 60

    def _cell_center(self, cx, cy):
        return self.x0 + cx * self.size + self.size // 2, self.y0 + cy * self.size + self.size // 2

    def update(self, fi):
        for x, y in fi.clicks:
            cx, cy = (x - self.x0) // self.size, (y - self.y0) // self.size
            if not (0 <= cx < self.n and 0 <= cy < self.n):
                continue
            if (cx, cy) == self.odd_cell:
                self.level += 1
                self._new_board()
            else:
                self.lives -= 1
                if self.lives <= 0:
                    self.end_episode()
                    return
        self.value = self.level

    def draw(self, d):
        for cx in range(self.n):
            for cy in range(self.n):
                col = self.odd if (cx, cy) == self.odd_cell else self.base
                x, y = self.x0 + cx * self.size, self.y0 + cy * self.size
                d.rectangle((x + 2, y + 2, x + self.size - 3, y + self.size - 3), fill=col)
        for i in range(self.lives):
            d.ellipse((W - 30 - i * 24, 12, W - 14 - i * 24, 28), fill=(220, 60, 60))

    def render(self):
        img = super().render()
        from PIL import ImageDraw
        from .base import _FONT
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, 220, 40), fill=self.bg)
        d.text((12, 8), f"SCORE {int(self.value)}", fill=(30, 30, 30), font=_FONT)
        return img

    def oracle(self):
        # The board seen here may already be answered by the previous reply.
        if getattr(self, "_answered", None) == (self.episodes, self.level):
            return Action("skip", {})
        self._answered = (self.episodes, self.level)
        x, y = self._cell_center(*self.odd_cell)
        return Action("click", {"x": x, "y": y})


GAMES = {g.game_id: g for g in (Runner, Shooter, Lanes, Whack, Gems, OddTile)}
