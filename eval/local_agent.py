"""Our whole Kaggle agent on this machine, with a small model in place of the 185 GB one.

    kaggle/local_model.ps1 start                       (the model server, on 127.0.0.1:8001)
    $env:NB = "<submission folder>\\<notebook>.ipynb"
    python eval/real_games.py --set testbed --games trex --minutes 3 --jobs 1 --agent eval/local_agent.py --out <folder>

The notebook's cells run as they are, without the ones that install or start Kaggle's model. It answers: does the
agent run from start to finish, and does the model understand our texts and use the skills. It does NOT predict the
score: the small model is weaker and answers at another speed. One game at a time, or the games share its speed.

<out>/<game>/trace.jsonl is the same as in the labs. LOCAL_THINK sets the coach's reasoning tokens (default 0, Kaggle: 2000).
"""
import contextlib, importlib, io, json, os, random, shlex, signal, socket, subprocess, sys, tempfile, threading, time, types, warnings
import urllib.request
from pathlib import Path

import numpy as np

RERUN, FULL_COMMIT, NOTEBOOK_START_TIME = True, False, time.time()
SERVED_MODEL_NAME, SERVED_MODEL_PORT = "flashnext", int(os.environ.get("LOCAL_PORT", 8001))
FLASH_URL = f"http://127.0.0.1:{SERVED_MODEL_PORT}"
FLASH_ARGS = FLASH_PROC = None
WORKING_DIR = Path(tempfile.mkdtemp(prefix="local_agent")).as_posix()


def _flash_healthy(timeout=2.0):
    try:
        with urllib.request.urlopen(f"{FLASH_URL}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def show_log_tail(*a):
    pass


def launch_flash():
    raise RuntimeError("the local server is started by kaggle/local_model.ps1")


if not _flash_healthy():
    raise SystemExit(f"no model server at {FLASH_URL}: run kaggle/local_model.ps1 start")
for _c in json.loads(Path(os.environ["NB"]).read_text(encoding="utf-8"))["cells"]:
    _s = "".join(_c["source"]).replace("/kaggle/working", WORKING_DIR)
    if _c["cell_type"] != "code" or any(k in _s for k in ("import sglang, torch", "def _find_dir", "GGAInferenceServer().run()")):
        continue
    if _s.startswith("%%writefile"):
        _head, _body = _s.split("\n", 1)
        _p = Path(_head.split()[1])
        _p.parent.mkdir(parents=True, exist_ok=True)
        _p.write_text(_body, encoding="utf-8")
        continue
    if WORKING_DIR not in sys.path:
        sys.path[:0] = [WORKING_DIR, WORKING_DIR + "/o1"]
    sys.path_importer_cache.clear()
    importlib.invalidate_caches()
    exec(compile(_s, "cell", "exec"), globals())

# a smaller memory for the conversations than on Kaggle, and less reasoning: this model writes more slowly
COACH_THINK = int(os.environ.get("LOCAL_THINK", 0))
LAB_THINK = min(LAB_THINK, COACH_THINK)
if not COACH_THINK:                                # cut off while it reasons, this model repeats its answer again and again
    _post_full = FlashNextBackend._post_full
    FlashNextBackend._post_full = lambda self, body, timeout: _post_full(
        self, dict(body, chat_template_kwargs={"enable_thinking": False}, stop=["</think>", "<think>"]), timeout)
CONVO_TRIM_AT, LAB_TRIM_AT = 14000, 14000
LAB_OUT = min(LAB_OUT, 1500)

if os.name == "nt":
    def _read(self, k, deadline):
        """The helper's answer; Windows cannot select() on a pipe, so a thread reads and we wait for it."""
        got = []
        t = threading.Thread(target=lambda: got.append(self.p.stdout.read(k)), daemon=True)
        t.start()
        t.join(max(0.0, deadline - time.time()))
        if not got:
            raise TimeoutError("took too long")
        if len(got[0]) < k:
            raise EOFError("the tool process ended")
        return got[0]
    LabWorker._read = _read



def _leave():
    """The game is over: do not wait for answers the model is still writing."""
    LAB.worker.stop()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


threading._register_atexit(_leave)       # runs before Python waits for the coach's and the lab's threads
TRACE = {"file": None, "t": 0.0}
if "--out" in sys.argv and "--games" in sys.argv:
    TRACE["file"] = open(Path(sys.argv[sys.argv.index("--out") + 1]) / sys.argv[sys.argv.index("--games") + 1] / "trace.jsonl",
                         "w", encoding="utf-8")


def trace(**row):
    if TRACE["file"] is not None:
        TRACE["file"].write(json.dumps({"t": round(TRACE["t"], 2), **row}, default=str) + "\n")
        TRACE["file"].flush()


_advice, _turn = QwenAgent._read_advice, Lab._turn


def _logged_advice(self, advice, *a, **k):
    trace(coach=str(advice)[:6000])
    out = _advice(self, advice, *a, **k)
    trace(notes=self.notes, controller=bool(self.ctl is not None and self.ctl.on), turns=self.turn_hold, ctl_note=self.ctl_note)
    return out


def _logged_turn(self, *a, **k):
    t0 = time.time()
    out = _turn(self, *a, **k)
    trace(lab=str(out)[:4000], seconds=round(time.time() - t0, 1))
    return out


_converse, ASKED = FlashNextBackend._converse, [0]


def _logged_converse(self, convo, system, images, text, prefill, max_new):
    """Keep what the coach was shown: <game>/asked-<n>.txt and its pictures."""
    if TRACE["file"] is not None:
        n, to = ASKED[0], Path(TRACE["file"].name).parent
        ASKED[0] += 1
        (to / f"asked-{n}.txt").write_text((system + "\n\n==== USER ====\n" if n == 0 else "") + text, encoding="utf-8")
        for i, im in enumerate(images):
            im.convert("RGB").save(to / f"asked-{n}-{i}.jpg", quality=90)
    t0 = time.time()
    out = _converse(self, convo, system, images, text, prefill, max_new)
    trace(coach_seconds=round(time.time() - t0, 1), pictures=len(images), tokens=convo.tokens)
    return out


FlashNextBackend._converse = _logged_converse
QwenAgent._read_advice, Lab._turn = _logged_advice, _logged_turn
_Agent = Agent


class Agent(_Agent):
    def step(self, obs, tools):
        TRACE["t"], t0 = obs.elapsed_s, time.time()
        action = super().step(obs, tools)
        model = getattr(self.fallback, "gemma", None)
        trace(mode=getattr(model, "mode", None), menu=getattr(self.fallback, "on_menu", None),
              did=str(getattr(self.fallback, "last_action", None))[:200], ms=round(1000 * (time.time() - t0)))
        return action


if not MANAGER.wait_until(time.time() - NOTEBOOK_START_TIME + 120):
    raise SystemExit("the model server does not answer")
