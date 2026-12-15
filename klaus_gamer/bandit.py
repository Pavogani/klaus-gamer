"""Thompson-sampling bandit over strategies, with memory carried across games.

Per game, each usable macro has a Beta(alpha, beta) belief. A window's reward in
[0, 1] is turned into a Bernoulli outcome (the standard trick for fractional
rewards). Results from finished games feed the priors of later games of the same
genre, which is how the agent "learns while it plays" across the 32 games.
"""
from __future__ import annotations

import random
from collections import defaultdict


class Bandit:
    def __init__(self, arms, priors=None, rng=None):
        self.rng = rng or random.Random(0)
        self.ab = {a: list((priors or {}).get(a, (1.0, 1.0))) for a in arms}

    def choose(self, boost=None) -> str:
        best, best_v = None, -1.0
        for a, (al, be) in self.ab.items():
            v = self.rng.betavariate(al, be)
            if boost and a in boost:
                v += boost[a]
            if v > best_v:
                best, best_v = a, v
        return best

    def update(self, arm: str, reward: float):
        reward = min(1.0, max(0.0, reward))
        win = self.rng.random() < reward
        self.ab[arm][0 if win else 1] += 1.0

    def mean(self, arm):
        al, be = self.ab[arm]
        return al / (al + be)


class CrossGameMemory:
    """Remembers how each macro did per genre, to warm-start the next game."""

    def __init__(self, weight=0.3, cap=6.0):
        self.weight, self.cap = weight, cap
        self.stats = defaultdict(lambda: [0.0, 0.0])   # (genre, macro) -> [wins, losses]

    def absorb(self, genre: str, bandit: Bandit, base_priors: dict):
        for arm, (al, be) in bandit.ab.items():
            a0, b0 = base_priors.get(arm, (1.0, 1.0))
            s = self.stats[(genre, arm)]
            s[0] += max(0.0, al - a0)
            s[1] += max(0.0, be - b0)

    def priors(self, genre: str, base_priors: dict, arms) -> dict:
        out = {}
        for arm in arms:
            a0, b0 = base_priors.get(arm, (1.0, 1.0))
            w, l = self.stats.get((genre, arm), (0.0, 0.0))
            out[arm] = (a0 + min(self.cap, w * self.weight), b0 + min(self.cap, l * self.weight))
        return out
