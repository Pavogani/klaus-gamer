"""Eval gate: scores an agent build on the stand-in games and compares it with the
recorded baseline, the same way the competition scores (0 = doing nothing,
1 = human level, capped at 1, plain mean over games).

Each seed is one agent instance playing every game back to back, as in the
competition, so cross-game memory is exercised. Seeds run in parallel processes.

Usage:
    python eval/gate.py                          # check against eval/baseline.json
    python eval/gate.py --update-baseline        # record this build as the baseline
    python eval/gate.py --minutes 10 --seeds 0,1,2,3 --jobs 4

Exit code 0 = pass, 1 = fail (mean dropped by more than --tol, one game dropped by
more than --game-tol, or any action was refused), 2 = no calibration yet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.games.catalog import GAMES  # noqa: E402
from sim.play import load_agent, play_game  # noqa: E402

EVAL = ROOT / "eval"
RESULTS = EVAL / "results"


def repro_stamp(agent_path: Path, args) -> dict:
    """Code SHA, environment and config, so every number can be traced and rerun."""
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    files = sorted(list((ROOT / "klaus_gamer").glob("*.py")) + [agent_path])
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    import numpy
    import PIL
    return {
        "git_sha": sh(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(sh(["git", "status", "--porcelain"])),
        "agent_code_sha256": h.hexdigest()[:16],
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pillow": PIL.__version__,
        "platform": platform.platform(),
        "args": vars(args),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def normalise(value, cal):
    span = cal["human"] - cal["floor"]
    return min(1.0, max(0.0, (value - cal["floor"]) / span)) if span > 0 else 0.0


def _run_seed(job):
    agent_spec, game_ids, minutes, seed, latency = job
    agent = load_agent(agent_spec)          # one instance for all games, like Kaggle
    out = {}
    for gid in game_ids:
        r = play_game(agent, gid, minutes, seed, latency)
        out[gid] = {"value": r.best_value, "episodes": r.episodes, "refused": r.refused,
                    "latency_ms": round(r.mean_latency_ms, 2), "timed_out": r.timed_out}
    return seed, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default=str(ROOT / "agent.py"))
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--latency-ms", type=float, default=None,
                    help="charge a fixed think time instead of the measured one (repeatable runs)")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--game-tol", type=float, default=0.15)
    ap.add_argument("--update-baseline", action="store_true")
    a = ap.parse_args(argv)

    cal_path = EVAL / "calibration.json"
    if not cal_path.exists():
        print("No eval/calibration.json yet. Run: python eval/calibrate.py")
        return 2
    cal_all = json.loads(cal_path.read_text())
    if abs(float(cal_all.get("minutes", a.minutes)) - a.minutes) > 1e-9:
        print(f"Calibration was made at {cal_all['minutes']} min per game; run the gate with "
              f"--minutes {cal_all['minutes']}, or recalibrate at {a.minutes} min first.")
        return 2
    cal = cal_all["games"]
    seeds = [int(s) for s in a.seeds.split(",")]
    gids = list(GAMES)
    jobs = [(a.agent, gids, a.minutes, s, a.latency_ms) for s in seeds]
    per_seed = {}
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for seed, out in pool.map(_run_seed, jobs):
            per_seed[seed] = out

    games = {}
    for gid in gids:
        vals = [per_seed[s][gid]["value"] for s in seeds]
        norms = [normalise(v, cal[gid]) for v in vals]
        games[gid] = {"score": round(sum(norms) / len(norms), 4),
                      "raw_mean": round(sum(vals) / len(vals), 3),
                      "latency_ms": max(per_seed[s][gid]["latency_ms"] for s in seeds),
                      "refused": sum(per_seed[s][gid]["refused"] for s in seeds),
                      "timed_out": any(per_seed[s][gid]["timed_out"] for s in seeds)}
    mean = round(sum(g["score"] for g in games.values()) / len(games), 4)
    result = {"mean": mean, "games": games, "per_seed": per_seed,
              "stamp": repro_stamp(Path(a.agent).resolve(), a)}

    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = (result["stamp"]["git_sha"] or result["stamp"]["agent_code_sha256"])[:10]
    out_path = RESULTS / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}.json"
    out_path.write_text(json.dumps(result, indent=2))

    print(f"\n{'game':14s} {'score':>6s} {'raw':>9s} {'ms':>6s}")
    for gid, g in games.items():
        print(f"{gid:14s} {g['score']:6.3f} {g['raw_mean']:9.2f} {g['latency_ms']:6.1f}")
    print(f"{'MEAN':14s} {mean:6.3f}    (saved {out_path.relative_to(ROOT)})")

    refused = {gid: g["refused"] for gid, g in games.items() if g["refused"]}
    if refused:
        print(f"GATE FAIL: actions refused by the harness {refused}")
        return 1

    base_path = EVAL / "baseline.json"
    if a.update_baseline:
        base_path.write_text(json.dumps({"mean": mean, "games": {k: v["score"] for k, v in games.items()},
                                         "stamp": result["stamp"]}, indent=2))
        print("Baseline updated.")
        return 0
    if not base_path.exists():
        print("No baseline yet. Run with --update-baseline to record one.")
        return 0
    base = json.loads(base_path.read_text())
    fails = []
    if mean < base["mean"] - a.tol:
        fails.append(f"mean {mean:.3f} < baseline {base['mean']:.3f} - {a.tol}")
    for gid, g in games.items():
        b = base["games"].get(gid)
        if b is not None and g["score"] < b - a.game_tol:
            fails.append(f"{gid} {g['score']:.3f} < baseline {b:.3f} - {a.game_tol}")
        if g["timed_out"]:
            fails.append(f"{gid} hit the 90 s decision limit")
    if fails:
        print("GATE FAIL:\n  " + "\n  ".join(fails))
        return 1
    print(f"GATE PASS (baseline mean {base['mean']:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
