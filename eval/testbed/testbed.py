"""Fetch our own test games (listed in games.json next to this file).

The test set stands in for the hidden games: small open-source browser games, none of them from
the competition. Their files are NOT in this repo. `fetch` downloads each one at a pinned commit:

    python eval/testbed/testbed.py fetch --dest S:\\src\\Pavogani\\kaggle-data\\testbed

`reference` is our rough guess at what a person scores in 10 minutes, not a measurement, so use the
scores to compare builds with each other, never as a forecast of the leaderboard.
`held_out` games are for checking a finished change. Do not look at them while tuning.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

LIST = Path(__file__).with_name("games.json")


def git(*args, cwd):
    subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.symlinks=false", "-c", "core.hooksPath=",
                    *args], cwd=cwd, check=True, capture_output=True, text=True)


def fetch(dest: Path) -> int:
    spec, bad = json.loads(LIST.read_text(encoding="utf-8")), 0
    root = dest / "assets"
    for gid, g in spec["games"].items():
        d = root / gid
        try:
            if not (d / ".git").exists():
                d.mkdir(parents=True, exist_ok=True)
                git("init", "-q", cwd=d)
                git("fetch", "-q", "--depth", "1", f"https://github.com/{g['source']}.git", g["commit"], cwd=d)
                git("checkout", "-q", "FETCH_HEAD", cwd=d)
            problems = [] if (root / g["entry"]).is_file() else ["entry page missing"]
            for rel, find, _ in g.get("patch", []):
                n = (root / gid / rel).read_text(encoding="utf-8").count(find)
                if n != 1:
                    problems.append(f"score hook found {n} times in {rel}")
        except (subprocess.CalledProcessError, OSError) as exc:
            problems = [getattr(exc, "stderr", None) or str(exc)]
        bad += bool(problems)
        print(f"{gid:18s} {g['license']:10s} {'ok' if not problems else '; '.join(problems)}")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fetch"])
    ap.add_argument("--dest", required=True, type=Path)
    a = ap.parse_args()
    sys.exit(fetch(a.dest.resolve()))
