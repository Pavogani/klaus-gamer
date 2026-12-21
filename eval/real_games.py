"""Play the sample games, or our own test games, on the competition's harness on this machine.

The official runner needs Linux signals, so on Windows this drives the harness's
`gga.game.Game` class directly: same browser, same 20 fps clock, same 200 ms decision
grid, same action checks, and the agent's real thinking time counts.

Kaggle withholds its score readers, so scores here are our own readings of the page:
  off_line             the game's own best score
  blarglike            the game's own best score
  asteroid_capitalist  dollars, through a one-line local patch that exposes the counter
  cavebots             no reading (compiled game): look at the contact sheet
They are an estimate for comparing builds, not the official score. The readings never
reach the agent.

Each game writes <out>/<game>/: result.json, steps.jsonl, sheet.jpg (frames over time).

Usage (competition data outside this repo, see kaggle/RECONCILE.md):
    $env:GGA_DATA = "S:\\src\\Pavogani\\kaggle-data\\generalist-gaming-agent\\data"
    python eval/real_games.py --minutes 2 --jobs 4

Our own test set (eval/testbed, open-source games we had never tuned for):
    python eval/testbed/testbed.py fetch --dest S:\\src\\Pavogani\\kaggle-data\\testbed
    python eval/real_games.py --set testbed --games dev --minutes 2 --jobs 4
`dev` games are for tuning, `held_out` for checking a finished change, `all` is both.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import io
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GAMES = ("asteroid_capitalist", "blarglike", "cavebots", "off_line")
POLL_EVERY = 5             # decisions between score readings
SHEET_FRAMES = 20

READ = {
    "off_line": "() => Math.max(Number(score) || 0, Number(highScore) || 0)",
    "blarglike": "() => Math.max(Number(global.gmlplayer_score) || 0, Number(global.gmlhigh_score) || 0)",
    "asteroid_capitalist": "() => globalThis.__kgBest || 0",
}
TESTBED_LIST = Path(os.environ.get("KG_TESTBED_LIST") or Path(__file__).resolve().parent / "testbed" / "games.json")
ASTEROID_JS = "Action/asteroid-capitalist/web_build/dist/app.js"
ASTEROID_ANCHOR = "x.score+=t,"


def load_agent(path: Path):
    spec = importlib.util.spec_from_file_location("submitted_agent", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Agent()


def mirror_score(assets: Path, edits) -> None:
    """Serve game files with their score counter mirrored to a global (in memory, never on disk).
    edits: (file, text to find, replacement); the text must occur exactly once."""
    from gga import browser
    bodies = {}
    for rel, find, new in edits:
        text = (assets / rel).read_bytes().decode("utf-8")
        if text.count(find) != 1:
            raise SystemExit(f"{rel}: the score hook occurs {text.count(find)} times, expected once")
        bodies[rel] = text.replace(find, new).encode()
    serve = browser._serve_assets
    browser._serve_assets = lambda patched, token: serve({**patched, **bodies}, token)


def use_testbed(folder: Path, game_id: str) -> str:
    """Point the harness at our own games instead of Kaggle's; returns the score expression."""
    from gga import browser, game, spec
    games = spec.load_games(TESTBED_LIST)
    spec.ASSETS = browser.ASSETS = folder / "assets"
    game.load_games = lambda: games
    row = json.loads(TESTBED_LIST.read_text(encoding="utf-8"))["games"][game_id]
    mirror_score(folder / "assets", [(f"{game_id}/{rel}", find, new) for rel, find, new in row["patch"]])
    return row["read"]


def sheet(frames, path: Path) -> None:
    from PIL import Image, ImageDraw
    if not frames:
        return
    pick = [frames[i * len(frames) // SHEET_FRAMES] for i in range(min(SHEET_FRAMES, len(frames)))]
    w, h, cols = 384, 240, 4
    out = Image.new("RGB", (w * cols, h * -(-len(pick) // cols)))
    for i, (t, jpg) in enumerate(pick):
        im = Image.open(io.BytesIO(jpg)).convert("RGB")
        im.thumbnail((w, h))
        x, y = i % cols * w, i // cols * h
        out.paste(im, (x, y))
        ImageDraw.Draw(out).text((x + 4, y + 4), f"{t:.0f}s", fill=(255, 0, 255))
    out.save(path, quality=85)


def play(data: Path, game_id: str, agent_path: Path, minutes: float, out: Path,
         testbed: Path | None = None) -> dict:
    sys.path[:0] = [str(data), str(ROOT)]
    os.environ.setdefault("GGA_HEADLESS", "1")
    from gga.game import Game
    from gga.protocol import EpisodeEnded
    from gga.scoring import floor_of, normalize
    js = READ.get(game_id)
    if testbed:
        js = use_testbed(testbed, game_id)
    elif game_id == "asteroid_capitalist":
        mirror_score(data / "assets", [(ASTEROID_JS, ASTEROID_ANCHOR, ASTEROID_ANCHOR
                     + "globalThis.__kgBest=Math.max(globalThis.__kgBest||0,x.score),")])
    out.mkdir(parents=True, exist_ok=True)
    agent = load_agent(agent_path)
    game = Game(game_id)
    best, read_errors = None, 0
    think, refused, errors, kept = [], [], [], []

    def poll():
        nonlocal best, read_errors
        if js is None:
            return
        try:
            v = asyncio.run_coroutine_threadsafe(game._browser.page.evaluate(js), game._loop).result(5)
            best = v if best is None else max(best, v)
        except Exception:                      # e.g. the game's globals are not there yet
            read_errors += 1

    log = (out / "steps.jsonl").open("w", encoding="utf-8")
    try:
        game.initialize({"minutes": minutes})
        tools = game.tools()
        began = time.monotonic()
        while not game.is_terminal():
            try:
                obs = game.get_observation()
            except EpisodeEnded:
                break
            if obs.info.get("remaining_s") == 0.0:
                break
            if not kept or obs.elapsed_s - kept[-1][0] >= 1.0:
                kept.append((obs.elapsed_s, obs.image))
            t0 = time.perf_counter()
            try:
                action = agent.step(obs, tools)
                tool, params = action.tool, action.params
            except Exception as exc:           # the evaluation plays skip here
                errors.append(repr(exc))
                tool, params = "skip", {}
            think.append((time.perf_counter() - t0) * 1000)
            res = game.handle_tool(tool, params)
            if not res.get("ok") and res.get("error") != "episode is stopped":
                refused.append(f"{tool}: {res.get('error')}")
            if len(think) % POLL_EVERY == 0:
                poll()
            log.write(json.dumps({"t": obs.elapsed_s, "macro": getattr(agent, "macro", None), "tool": tool,
                                  "params": params, "ok": res.get("ok"), "best": best}) + "\n")
        # game.render_stats needs Linux; game seconds per wall second says the same here
        speed = round(game.elapsed_s / (time.monotonic() - began), 3)
    finally:
        log.close()
        driver_error = game.driver_error
        game.stop()
    scoring = game.spec.scoring or {}
    score = (normalize(best, scoring["reference"], scoring.get("direction", "maximize"), floor_of(scoring))
             if best is not None else None)
    result = {"game": game_id, "minutes": minutes, "raw_best": best,
              "score_estimate": None if score is None else round(score, 4),
              "decisions": len(think), "think_ms_median": round(statistics.median(think), 1) if think else None,
              "think_ms_max": round(max(think), 1) if think else None,
              "refused": len(refused), "refused_first": refused[:3],
              "agent_errors": len(errors), "agent_errors_first": errors[:3],
              "read_errors": read_errors, "driver_error": driver_error, "render_speed": speed}
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    sheet(kept, out / "sheet.jpg")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("GGA_DATA"), help="the unpacked competition data")
    ap.add_argument("--agent", default=str(ROOT / "agent.py"))
    ap.add_argument("--set", choices=("samples", "testbed"), default="samples")
    ap.add_argument("--testbed", default=None, help="fetched test games (default: next to the competition data)")
    ap.add_argument("--games", default="all", help="all, names, or with --set testbed: dev, held_out")
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not a.data or not (Path(a.data) / "gga" / "protocol.py").exists():
        print("Set GGA_DATA (or --data) to the unpacked competition data folder.")
        return 2
    data = Path(a.data).resolve()
    out = Path(a.out or data.parent.parent / "runs" / time.strftime("%Y%m%d-%H%M%S")).resolve()
    testbed, known = None, {g: {} for g in GAMES}
    if a.set == "testbed":
        testbed = Path(a.testbed or data.parent.parent / "testbed").resolve()
        known = json.loads(TESTBED_LIST.read_text(encoding="utf-8"))["games"]
    if a.games == "all":
        ids = list(known)
    elif testbed and a.games in ("dev", "held_out"):
        ids = [g for g, row in known.items() if row["held_out"] == (a.games == "held_out")]
    else:
        ids = a.games.split(",")
    if unknown := [g for g in ids if g not in known]:
        print(f"unknown games: {unknown}; choose from {list(known)}")
        return 2
    if a.worker:
        play(data, ids[0], Path(a.agent).resolve(), a.minutes, out / ids[0], testbed)
        return 0
    waiting, running, failed = list(ids), {}, []
    while waiting or running:                  # one process per game: each owns a browser
        while waiting and len(running) < a.jobs:
            g = waiting.pop(0)
            (out / g).mkdir(parents=True, exist_ok=True)
            logf = (out / g / "agent.log").open("w", encoding="utf-8")
            running[g] = subprocess.Popen(
                [sys.executable, __file__, "--worker", "--data", str(data), "--agent", a.agent,
                 "--games", g, "--minutes", str(a.minutes), "--out", str(out), "--set", a.set,
                 *(["--testbed", str(testbed)] if testbed else [])],
                stdout=logf, stderr=subprocess.STDOUT)
        time.sleep(0.5)
        for g, p in list(running.items()):
            if p.poll() is not None:
                del running[g]
                if p.returncode:
                    failed.append(g)
    scores = []
    print(f"{'game':20s} {'score*':>7s} {'raw':>8s} {'turns':>6s} {'ms':>6s} {'refused':>7s} {'errors':>6s}")
    bad = False
    for g in ids:
        f = out / g / "result.json"
        if g in failed or not f.exists():
            print(f"{g:20s} FAILED, see {out / g / 'agent.log'}")
            bad = True
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        bad |= bool(r["refused"] or r["agent_errors"] or r["driver_error"])
        if r["render_speed"] < 0.95:
            print(f"{g}: rendered at {r['render_speed']}x real time; use fewer --jobs")
        sc = "-" if r["score_estimate"] is None else f"{r['score_estimate']:.3f}"
        if r["score_estimate"] is not None:
            scores.append(r["score_estimate"])
        raw = "-" if r["raw_best"] is None else f"{r['raw_best']:.0f}"
        print(f"{g:20s} {sc:>7s} {raw:>8s} {r['decisions']:6d} {r['think_ms_median']:6.1f} "
              f"{r['refused']:7d} {r['agent_errors']:6d}")
    if scores:
        print(f"{'MEAN':20s} {statistics.mean(scores):7.3f}  over {len(scores)} scored games, "
              f"{sum(s > 0 for s in scores)} above zero")
    print(f"* our own estimate at {a.minutes:g} min (the competition plays 10). Files: {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
