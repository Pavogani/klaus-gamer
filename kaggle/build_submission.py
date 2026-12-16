"""Build a submission notebook: a public model notebook with Klaus Gamer as its safety net.

    python kaggle/build_submission.py --base <folder of the base submission> --out <new folder>
        --title "Klaus Gamer 02 safety net"

The base is a copy of ozertuu's public "GGA Agent 0.429+" notebook (its own credits stay in it). Changes:
- while the model server loads, restarts or is gone, Klaus Gamer plays instead of blind probes;
- a controller the model sends without its CODE: label is used, not dropped;
- the start step tries the start keys named in the controls first, and never a pause key;
- in the scored rerun, a model server that cannot start no longer ends the notebook. In an ordinary
  save it still does, so the problem is seen before submitting.
Every edit must match exactly once, so a changed base notebook fails here and not on Kaggle.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EDITS = [
    # the model server may fail in the rerun
    ("""    FLASH_ARGS, FLASH_ENV = _prepare_flashnext(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or ""), str(WHEELHOUSE_DIR))
    threading.Thread(target=precache, args=(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or FLASH_MODEL_DIR)),
                     kwargs={"threads": 8}, daemon=True).start()
    print("\\n" + shlex.join(FLASH_ARGS) + "\\n")
    launch_flash()
""", """    try:
        FLASH_ARGS, FLASH_ENV = _prepare_flashnext(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or ""), str(WHEELHOUSE_DIR))
        threading.Thread(target=precache, args=(str(FLASH_MODEL_DIR), str(FLASH_DRAFT_DIR or FLASH_MODEL_DIR)),
                         kwargs={"threads": 8}, daemon=True).start()
        print("\\n" + shlex.join(FLASH_ARGS) + "\\n")
        launch_flash()
    except Exception as e:
        if not RERUN:
            raise
        FLASH_ARGS = None
        print('model server failed to start, Klaus Gamer plays alone:', repr(e)[:500])
"""),
    ("""    MANAGER.wait_until(SERVE_AT_S)
""", """    try:
        if FLASH_ARGS is not None or _flash_healthy():
            MANAGER.wait_until(SERVE_AT_S)
    except Exception as e:
        if not RERUN:
            raise
        print('serving without the model:', repr(e)[:500])
"""),
    # Klaus Gamer plays whenever the model does not
    ("""            ops = parse_program(UNSTICK[self.unstick_i % len(UNSTICK)])
            self.unstick_i += 1
            return self._send(ops, W, H, el, None), 1.0
""", """            self.last_tool = None
            return self.klaus.step(obs, tools), 0.0
"""),
    ("""        self.table, self._tools_id = ToolTable([]), None
        self._new_game()
""", """        self.table, self._tools_id = ToolTable([]), None
        self.klaus = KlausGamer()
        self._new_game()
"""),
    # a controller sent without its "CODE:" label was dropped: 32 of 124 in our first lab run
    ("""        m = re.search(r'(?im)^[ \\t*#]*CODE[ \\t*]*:', out)
        if not m:
            return
        rest = out[m.end():]
""", """        m = re.search(r'(?im)^[ \\t*#]*CODE[ \\t*]*:', out)
        if m:
            rest = out[m.end():]
        else:
            m = re.search(r'```[ \\t]*(?:python|py)?[ \\t]*\\n(?=[\\s\\S]*?def control)', out, re.I)
            if not m:
                return
            rest = out[m.start():]
"""),    # the start step tries the start keys the controls name first, and never a pause key
    ("""        super()._new_game(info)
        if getattr(self, 'gemma', None) is not None:
""", """        super()._new_game(info)
        if info is not None:
            self.candidates = named_first(info["controls"], self.candidates)
        if getattr(self, 'gemma', None) is not None:
"""),
]

NAMED_FIRST = '''
def named_first(controls, candidates):
    """The public start step's inputs, with the named start keys in front and the pause keys left out."""
    from klaus_gamer.controls import parse_controls
    from o1_actions import parse_option
    try:
        told = parse_controls(controls)
        avoid = {f"tap {k}".lower() for k in told.avoid}
        named = [o for o in (parse_option(f"tap {k}") for k in told.start) if o is not None]
        out, seen = [], set()
        for o in [*named, *candidates]:
            if o.label not in seen and o.label.lower() not in avoid:
                seen.add(o.label)
                out.append(o)
        return out or candidates
    except Exception as e:
        print('named_first failed:', repr(e)[:200])
        return candidates
'''


def cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(True)}


def package_cells(folder="/kaggle/working/klaus"):
    cells = [cell(f"# Klaus Gamer: plays while the model server is not available\n"
                  f"import os, sys\nos.makedirs('{folder}/klaus_gamer', exist_ok=True)\nsys.path.insert(0, '{folder}')\n")]
    for f in sorted((ROOT / "klaus_gamer").glob("*.py")):
        cells.append(cell(f"%%writefile {folder}/klaus_gamer/{f.name}\n" + f.read_text(encoding="utf-8")))
    cells.append(cell("from klaus_gamer.agent import Agent as KlausGamer\n" + NAMED_FIRST))
    return cells


def build(base: Path, out: Path, title: str):
    meta = json.loads((base / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((base / meta["code_file"]).read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"]]
    for old, new in EDITS:
        at = [i for i, s in enumerate(sources) if old in s]
        if len(at) != 1 or sources[at[0]].count(old) != 1:
            raise SystemExit(f"edit matches {len(at)} cells, expected 1:\n{old}")
        sources[at[0]] = sources[at[0]].replace(old, new)
    for c, s in zip(nb["cells"], sources):
        c["source"] = s.splitlines(True)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    agent = next(i for i, s in enumerate(sources) if "class QwenAgent:" in s)
    nb["cells"][agent:agent] = package_cells()
    if nb.get("nbformat_minor", 0) >= 5:
        for i, c in enumerate(nb["cells"]):
            c.setdefault("id", f"kg{i}")
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    meta.update(id=f"{meta['id'].split('/')[0]}/{slug}", title=title, code_file=f"{slug}.ipynb", is_private=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{len(nb['cells'])} cells -> {out / meta['code_file']}\nkernel id {meta['id']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", required=True)
    a = ap.parse_args()
    build(a.base, a.out, a.title)