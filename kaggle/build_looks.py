"""Add our skills (kaggle/skills.py) and coach rules to the "looks + lab" notebook by goodpjw2008.

    python kaggle/build_looks.py <base submission folder> <new submission folder> "Klaus Gamer 12 skills"

The base is a private copy of the public notebook (its author is credited inside it). Every edit must match
exactly the expected number of times: the controller code exists twice, in the agent and in its lab worker.
"""
import ast
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILLS = (HERE / "skills.py").read_text(encoding="utf-8").strip("\n") + "\n\n"
ANCHOR = "    def pixel(self, x, y):\n"
KINDS = "\n\n".join((HERE / f).read_text(encoding="utf-8") for f in ("kinds.py", "startkeys.py"))
LAB_END = "print(f'lab on={LAB_ON}: up to"


def build(base: Path, out: Path, title: str) -> None:
    meta = json.loads((base / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((base / meta["code_file"]).read_text(encoding="utf-8"))
    from looks_edits import EDITS
    edits = [(ANCHOR, SKILLS + ANCHOR, 2), *EDITS, (LAB_END, "\n" + KINDS + "\n\n" + LAB_END, 1)]
    for old, new, times in edits:
        hits = 0
        for c in nb["cells"]:
            if c["cell_type"] != "code":
                continue
            s = "".join(c["source"])
            if old in s:
                hits += s.count(old)
                c["source"] = s.replace(old, new).splitlines(True)
        if hits != times:
            raise SystemExit(f"edit found {hits} times, expected {times}: {old[:80]!r}")
    for i, c in enumerate(nb["cells"]):
        s = "".join(c["source"])
        if c["cell_type"] == "code":
            ast.parse(s.split("\n", 1)[1] if s.startswith("%%writefile") else s, f"cell {i}")
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    out.mkdir(parents=True, exist_ok=True)
    meta.pop("id_no", None)
    meta.update(id=f"anthonycothran/{slug}", title=title, code_file=f"{slug}.ipynb", is_private=True)
    (out / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{len(edits)} edits -> {out / meta['code_file']}")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
