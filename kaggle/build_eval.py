"""Build a Kaggle notebook that plays our own test games with the model. Not for submission.

    python kaggle/build_eval.py --base <submission folder> --out <new folder> --title "Klaus Gamer lab 01"
        --dataset <owner>/klaus-gamer-testbed --games dev --minutes 4

It is the submission's notebook with the last cell (serve the competition) replaced by one that plays the
games in eval/testbed one after another and writes /kaggle/working/lab: per game result.json, steps.jsonl,
sheet.jpg and trace.jsonl (what the agent was doing, and every reply of the planning model).
"""
import argparse
import json
import re
from pathlib import Path

from build_looks import attach_cache

ROOT = Path(__file__).resolve().parent.parent

LAB = '''
import sys, time, json, traceback, zipfile
from pathlib import Path

sys.path.insert(0, f'{WORKING_DIR}/kg_eval')
import real_games

KG_OUT = Path(WORKING_DIR) / 'lab'
KG_OUT.mkdir(parents=True, exist_ok=True)
TRACE = {'file': None, 't': 0.0}


def trace(**row):
    if TRACE['file'] is not None:
        TRACE['file'].write(json.dumps({'t': round(TRACE['t'], 2), **row}, default=str) + '\\n')
        TRACE['file'].flush()


_advice = QwenAgent._read_advice
def _logged_advice(self, advice, *a, **k):
    trace(coach=str(advice)[:6000])
    out = _advice(self, advice, *a, **k)
    trace(notes=self.notes, controller=bool(self.ctl is not None and self.ctl.on), turns=self.turn_hold,
          ctl_note=self.ctl_note)
    return out
QwenAgent._read_advice = _logged_advice


class LabAgent(Agent):
    def step(self, obs, tools):
        TRACE['t'] = obs.elapsed_s
        t0 = time.time()
        action = super().step(obs, tools)
        model = getattr(self.fallback, 'gemma', None)
        trace(mode=getattr(model, 'mode', None), menu=getattr(self.fallback, 'on_menu', None),
              did=str(getattr(self.fallback, 'last_action', None))[:200], ms=round(1000 * (time.time() - t0)))
        return action


real_games.load_agent = lambda path: LabAgent()
if chromium.wait():
    print('warning: Chromium install returned an error')
if FLASH_ARGS is not None:
    MANAGER.wait_until(55 * 60)     # 185 GB of weights: 7 to 14 min as a rule, 47 min once; games without the model spoil the mean
print(f'model={MANAGER.state} at {time.time() - NOTEBOOK_START_TIME:.0f}s', flush=True)
listed = json.loads(real_games.TESTBED_LIST.read_text(encoding='utf-8'))['games']
ids = ([g for g, row in listed.items() if row['held_out'] == (LAB_GAMES == 'held_out')]
       if LAB_GAMES in ('dev', 'held_out') else LAB_GAMES.split(','))
import tarfile, tempfile
testbed = Path(tempfile.mkdtemp(prefix='testbed'))
with tarfile.open(next(Path(LAB_INPUT).rglob('klaus_testbed.bin'))) as packed:    # made by us from the fetched games
    packed.extractall(testbed, filter='data')
scores = {}
for g in ids:
    if time.time() - NOTEBOOK_START_TIME > LAB_STOP_S:
        print('time budget reached, not played:', g)
        continue
    (KG_OUT / g).mkdir(exist_ok=True)
    with open(KG_OUT / g / 'trace.jsonl', 'w', encoding='utf-8') as TRACE['file']:
        try:
            r = real_games.play(harness, g, Path('unused'), LAB_MINUTES, KG_OUT / g, testbed)
            scores[g] = r['score_estimate'] or 0.0
            print(f"LAB {g:14s} {scores[g]:.3f} raw {r['raw_best']} turns {r['decisions']} speed {r['render_speed']} "
                  f"refused {r['refused']} errors {r['agent_errors']} model {MANAGER.state}", flush=True)
        except Exception:
            print(f'LAB {g} FAILED', traceback.format_exc()[-1500:], flush=True)
    TRACE['file'] = None
if scores:
    print(f'LAB MEAN {sum(scores.values()) / len(scores):.3f} over {len(scores)}', flush=True)
'''


def cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(True)}


def build(a):
    meta = json.loads((a.base / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((a.base / meta["code_file"]).read_text(encoding="utf-8"))
    serve = [i for i, c in enumerate(nb["cells"]) if "GGAInferenceServer().run()" in "".join(c["source"])]
    if serve != [len(nb["cells"]) - 1]:
        raise SystemExit("expected the serve cell to be the last one")
    folder = "/kaggle/working/kg_eval"
    settings = (f"LAB_GAMES, LAB_MINUTES, LAB_STOP_S = {a.games!r}, {a.minutes!r}, {a.hours * 3600!r}\n"
                f"LAB_INPUT = '/kaggle/input'\n")
    # Kaggle refuses a notebook of 1 MB or more, and the builds are close to that: only the games to be played go in.
    listed = json.loads((ROOT / "eval/testbed/games.json").read_text(encoding="utf-8"))
    listed["games"] = {g: row for g, row in listed["games"].items()
                       if (row["held_out"] == (a.games == "held_out") if a.games in ("dev", "held_out") else g in a.games.split(","))}
    nb["cells"][-1:] = [
        cell(f"import os\nos.makedirs('{folder}/testbed', exist_ok=True)\n"),
        cell(f"%%writefile {folder}/real_games.py\n" + (ROOT / "eval/real_games.py").read_text(encoding="utf-8")),
        cell(f"%%writefile {folder}/testbed/games.json\n"
             + json.dumps(listed, ensure_ascii=False, separators=(",", ":"))),
        cell(settings + LAB)]
    for i, c in enumerate(nb["cells"]):
        if nb.get("nbformat_minor", 0) >= 5:
            c["id"] = f"lab{i}"
    slug = re.sub(r"[^a-z0-9]+", "-", a.title.lower()).strip("-")
    attach_cache(meta)
    meta.update(id=f"{meta['id'].split('/')[0]}/{slug}", title=a.title, code_file=f"{slug}.ipynb", is_private=True,
                dataset_sources=[*meta["dataset_sources"], a.dataset])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{len(nb['cells'])} cells -> {a.out / meta['code_file']}\nkernel id {meta['id']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--games", default="dev", help="dev, held_out or names")
    ap.add_argument("--minutes", type=float, default=4.0)
    ap.add_argument("--hours", type=float, default=2.5, help="start no new game after this long")
    build(ap.parse_args())