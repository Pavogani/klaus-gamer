"""Sets each stand-in game's 0 and 1 points, like the competition's scoring.

- floor: the score of doing nothing (the competition's 0)
- human: the oracle's score times a per-game factor (the competition's 1)

The oracle reads game state and reacts perfectly, so it plays better than a person.
HUMAN_FACTOR scales it down to a rough human level. These factors are guesses; play
the games yourself (python -m sim.view, on a machine with a display) and adjust.

Usage: python eval/calibrate.py --minutes 2 --seeds 0,1,2 --jobs 6
"""
from __future__ import annotations

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sim.games.catalog import GAMES
from sim.play import load_agent, play_game

HUMAN_FACTOR = {
    "dash_runner": 0.6,
    "star_guard": 0.7,
    "lane_racer": 0.7,
    "pop_targets": 0.7,
    "gem_maze": 0.9,
    "odd_tile": 0.25,
}
OUT = Path(__file__).with_name("calibration.json")


def _one(args):
    agent_spec, gid, minutes, seed = args
    r = play_game(load_agent(agent_spec), gid, minutes, seed, latency_ms=20)
    return agent_spec, gid, seed, r.best_value


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",")]
    jobs = [(spec, gid, a.minutes, s) for spec in ("noop", "oracle") for gid in GAMES for s in seeds]
    vals: dict = {}
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for spec, gid, seed, v in pool.map(_one, jobs):
            vals.setdefault(gid, {}).setdefault(spec, []).append(v)
    cal = {"minutes": a.minutes, "seeds": seeds, "games": {}}
    for gid, d in vals.items():
        floor = sum(d["noop"]) / len(d["noop"])
        oracle = sum(d["oracle"]) / len(d["oracle"])
        human = max(floor + 1e-6, floor + (oracle - floor) * HUMAN_FACTOR.get(gid, 0.8))
        cal["games"][gid] = {"floor": round(floor, 3), "oracle": round(oracle, 3),
                             "human": round(human, 3), "factor": HUMAN_FACTOR.get(gid, 0.8)}
        print(f"{gid:12s} floor={floor:8.2f} oracle={oracle:8.2f} human={human:8.2f}")
    OUT.write_text(json.dumps(cal, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
