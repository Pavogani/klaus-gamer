# Kaggle submission notebook

How a submission is made since Dec 21, 2026. (The older route, uploading `klaus_gamer/` as a dataset, is no longer used.)

## Public score versus final rank

The public board averages 16 games, 4 of them the sample games. The private board, which
decides the rank, has none of the sample games. The 0.429 public notebook plays those four
with scripted solvers. If the solvers score about 1.0 (their authors' local result), its
average on the 12 hidden public games is about (0.429 x 16 - 4) / 12 = 0.24. Compare builds
on that hidden-game figure, not on the headline score.

## Build

The base is a private copy of goodpjw2008's public "looks + lab" notebook, kept outside this repo.

```powershell
.venv\Scripts\python.exe kaggle\build_looks.py <base folder> <new folder> "Klaus Gamer NN name"
```

It puts `looks_edits.py`, `skills.py`, `kinds.py` and `startkeys.py` into the notebook. Every edit must match the base
exactly, or the build stops.

Add `coachfix` at the end for the coach changes of build 22 (`coachfix.py`), and `strokes` for the unbroken mouse
strokes of build 23 (`strokes.py`; build 23 has both).

Start-up: the notebook takes the installed model server from ozertuu's public cache notebook, whose author renames it now
and then. The builder writes its present name into the inputs. If a push says "not valid kernel sources", look the
new name up (same id, 147460304) and change `CACHE_NOW`. Without the cache the notebook installs the server itself, offline.

## Check here

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
.venv\Scripts\python.exe tests\test_looks_controllers.py <new.ipynb> <competition data folder>
.venv\Scripts\python.exe tests\test_looks_speed.py <base.ipynb> <new.ipynb>
.venv\Scripts\python.exe tests\test_looks_coach.py <new.ipynb> <competition data folder>    # builds with coachfix
.venv\Scripts\python.exe tests\test_looks_strokes.py <new.ipynb> <competition data folder>  # builds with strokes
```

## Check on Kaggle (a lab)

`build_eval.py` makes a private notebook in which the build plays our test set. `dev` is for tuning. `held_out` (11 games)
is for checking a finished build; use it rarely, and never tune on it. A build with the same games and minutes must be
run next to it, because single runs move a lot.

```powershell
.venv\Scripts\python.exe kaggle\build_eval.py --base <build folder> --out <lab folder> --title "Klaus Gamer lab NN" --dataset <our test-set dataset> --games held_out --minutes 4
.venv\Scripts\kaggle.exe quota
.venv\Scripts\kaggle.exe kernels push -p <lab folder>
.venv\Scripts\kaggle.exe kernels output <account>/klaus-gamer-lab-NN -p <lab folder>\output
```

The log ends with one `LAB <game>` line per game and `LAB MEAN`. Check that each line says `model ready`.

## Submit

Submitting, and choosing the two final picks, is Anthony's step: push the build folder, wait for the notebook to finish,
open it on Kaggle and click **Submit to Competition**. The score takes about 6 hours.
