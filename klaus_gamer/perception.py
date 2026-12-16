"""Cheap, model-free perception that runs in a few milliseconds per decision.

Works on a 160x120 copy of the frame. Gives the agent:
- how much the screen changed, and whether it looks stuck (static) or reset
- moving blobs (from the frames since the last decision)
- colour outliers (an odd tile, a target that stands out)
- a score signal: small changes in the top band of cells that rarely change,
  which is where most games print their score
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

SW, SH = 160, 120          # working resolution
GX, GY = 16, 12            # coarse grid (10x10 px cells at working resolution)
TOP_BAND_ROWS = 1          # grid rows treated as the score band (top ~8%)


def decode(img_any) -> Image.Image:
    """Accept JPEG bytes, base64 text, a PIL image or an array; obs.frames and obs.history
    hold (elapsed_s, jpeg) pairs, so those are accepted too."""
    if isinstance(img_any, (tuple, list)):
        img_any = img_any[-1]
    if isinstance(img_any, Image.Image):
        return img_any.convert("RGB")
    if isinstance(img_any, np.ndarray):
        return Image.fromarray(img_any.astype(np.uint8)).convert("RGB")
    if isinstance(img_any, str):
        img_any = base64.b64decode(img_any.split(",")[-1])
    return Image.open(io.BytesIO(img_any)).convert("RGB")


def small_rgb(img: Image.Image) -> np.ndarray:
    return np.asarray(img.resize((SW, SH), Image.BILINEAR), dtype=np.float32) / 255.0


@dataclass
class Percept:
    change: float = 0.0                 # mean abs change vs previous observation
    static_s: float = 0.0               # seconds the screen has been (almost) static
    reset: bool = False                 # a sudden full-screen change
    motion_blobs: list = field(default_factory=list)   # [(x, y, strength)] in full-res px
    outliers: list = field(default_factory=list)       # [(x, y, score)] in full-res px
    score_events: float = 0.0           # weighted score-band cell changes this decision
    width: int = 640
    height: int = 480


class Perception:
    def __init__(self):
        self.reset_game()

    def reset_game(self):
        self.prev: np.ndarray | None = None
        self.img: Image.Image | None = None     # the latest frame, decoded
        self.static_s = 0.0
        self.last_t = None
        self.cell_change_count = np.zeros((GY, GX), dtype=np.float32)
        self.n_updates = 0

    # ------------------------------------------------------------------ main
    def update(self, obs) -> Percept:
        info = getattr(obs, "info", {}) or {}
        img = self.img = decode(obs.image)
        w, h = int(info.get("width", img.width)), int(info.get("height", img.height))
        cur = small_rgb(img)
        p = Percept(width=w, height=h)
        t = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        dt = 0.2 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t

        if self.prev is not None:
            diff = np.abs(cur - self.prev).mean(axis=2)
            p.change = float(diff.mean())
            p.reset = p.change > 0.25
            cells = diff.reshape(GY, SH // GY, GX, SW // GX).mean(axis=(1, 3))
            changed = cells > 0.02
            self.n_updates += 1
            self.cell_change_count += changed
            freq = self.cell_change_count / max(1, self.n_updates)
            band = changed[:TOP_BAND_ROWS]
            rare = band & (freq[:TOP_BAND_ROWS] < 0.5)
            often = band & ~rare
            # Rarely-changing band cells are likely a score; constant ones (timers,
            # distance counters) still count, at a lower weight. Nothing counts while
            # the whole screen is resetting.
            p.score_events = 0.0 if p.reset else float(rare.sum() + 0.3 * often.sum())
            self.static_s = self.static_s + dt if p.change < 0.003 else 0.0
        p.static_s = self.static_s
        self.prev = cur

        p.motion_blobs = self._motion(obs, cur, w, h)
        p.outliers = self._outliers(cur, w, h)
        return p

    # ------------------------------------------------------------------ parts
    def _motion(self, obs, cur, w, h):
        frames = list(getattr(obs, "frames", None) or [])
        if not frames:
            return []
        try:
            first = small_rgb(decode(frames[0]))
        except Exception:
            return []
        diff = np.abs(cur - first).mean(axis=2)
        cells = diff.reshape(GY, SH // GY, GX, SW // GX).mean(axis=(1, 3))
        cells[:TOP_BAND_ROWS] = 0.0          # ignore the score band
        blobs = []
        for gy, gx in zip(*np.where(cells > 0.04)):
            blobs.append(((gx + 0.5) * w / GX, (gy + 0.5) * h / GY, float(cells[gy, gx])))
        blobs.sort(key=lambda b: -b[2])
        return blobs[:12]

    def _outliers(self, cur, w, h):
        """Odd-one-out colours: groups of uniform cells whose colour is rare on screen.

        Works on a 32x24 grid of 5x5 px cells (working resolution). Cells that straddle
        an edge (high internal spread) and background-coloured cells are ignored; the
        remaining cells are grouped by colour, and small groups are returned as
        targets, rarest first, at the group's centre.
        """
        gx, gy = 32, 24
        blocks = cur.reshape(gy, SH // gy, gx, SW // gx, 3)
        means = blocks.mean(axis=(1, 3))
        spread = blocks.std(axis=(1, 3)).mean(axis=2)
        border = np.concatenate([means[0], means[-1], means[:, 0], means[:, -1]])
        bg = np.median(border, axis=0)
        uniform = spread < 0.03
        uniform[: max(1, gy * TOP_BAND_ROWS // GY)] = False     # skip the score band
        not_bg = np.abs(means - bg).sum(axis=2) > 0.08
        mask = uniform & not_bg
        ys, xs = np.where(mask)
        if len(ys) < 3:
            return []
        cols = means[ys, xs]
        d = np.abs(cols[:, None, :] - cols[None, :, :]).sum(axis=2)
        same = d < 0.05
        counts = same.sum(axis=1)
        total = len(ys)
        out, used = [], np.zeros(total, dtype=bool)
        for i in np.argsort(counts):
            if used[i] or counts[i] > max(2, 0.25 * total):
                continue
            grp = same[i] & ~used
            used |= grp
            cx = (xs[grp].mean() + 0.5) * w / gx
            cy = (ys[grp].mean() + 0.5) * h / gy
            out.append((float(cx), float(cy), float(1.0 - counts[i] / total)))
            if len(out) >= 6:
                break
        return out
