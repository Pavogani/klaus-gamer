# Klaus Gamer

An agent for Kaggle's **Generalist Gaming Agent** competition (entry deadline
Feb 22, 2027; final submission Mar 1, 2027, both 11:59 PM UTC). The Klaus Project LLC.

One agent plays 32 unseen real-time browser games from raw frames, 10 minutes each,
with a decision point every 200 ms and no pausing. Score per game: 0 = doing nothing,
1 = human level, capped; leaderboard = plain mean.

## What is ours and what is borrowed

Since Dec 21 the entry is built on other people's public Kaggle notebooks. This is the split:

| Part | Whose |
|---|---|
| Actor + coach + controller design, "looks" tracker, "lab" | goodpjw2008's public notebook ["GGA: Many Versions, No Clear Gain"](https://www.kaggle.com/code/goodpjw2008/gga-many-versions-no-clear-gain-lb-0-414), released under the Apache 2.0 license (stated on its Kaggle page, read 2026-12-23); we start from a private copy and change it |
| Earlier layers inside that notebook (start step, sample-game solvers, model serving, model weights) | the authors credited in its own cells, which every build keeps |
| `kaggle/skills.py`: ready-made controllers (steer, fly, stack, route, paddle, jump, shoot) | ours |
| `kaggle/kinds.py`: asks what kind of game it is and starts a fitting skill | ours |
| `kaggle/startkeys.py`: holds back start and pause keys, and blind opening clicks, when they do harm | ours |
| `kaggle/coachfix.py` (from build 22): short first coach reply, "controller first" rule, asking again at once after a failed controller | ideas from jiaweiliu159's public notebook "GGA 0429 Plus Generic Fixes" (Apache 2.0); written anew and changed by us, the changes are listed in the file |
| `kaggle/strokes.py` (from build 23): a drag through several points as one unbroken stroke, for drawing shapes and paths | ours |
| Start-up cache: the installed model server, attached as an input | ozertuu's public notebook "GGA 0.414+ SGLang Cache Builder" (Apache 2.0) |
| `kaggle/looks_edits.py`: speed fix, key re-press, prompt changes | ours; the short passages it replaces are quoted from the base |
| `klaus_gamer/`, `sim/`, `eval/`, `tests/` | ours; the test-set games are open-source games by others and are not in this repo |

The base notebooks themselves are not in this repo. `klaus_gamer/`, described below, is our first agent without a
model. It is no longer the entry; builds 01 to 10 used it as the safety net.

## What's here

```
agent.py                 entry point (defines Agent), what Kaggle loads
klaus_gamer/
  agent.py               orchestrates the layers; one instance plays all games
  perception.py          model-free vision: change, stuck, motion, odd-one-out, score band
  starter.py             gets past start screens, and back into play after a game over
  controls.py            reads the brief into usable keys and a genre guess
  macros.py              strategy library (input programs, mostly `sequence`)
  bandit.py              Thompson sampling per game + memory across games
  coach.py               optional VLM coach on a background thread (OpenAI-compatible API)
  compat.py              uses gga.protocol on Kaggle, the stand-in locally
sim/                     stand-in harness: six original games, same timing rules
  protocol.py, inputs.py the protocol and input timing, from the Data tab
  play.py                run an agent on the games (thinking time is charged in game frames)
  view.py                play a game yourself (tkinter) to check the human level
  games/                 dash_runner, star_guard, lane_racer, pop_targets, gem_maze, odd_tile
eval/
  calibrate.py           sets each game's 0 (do nothing) and 1 (oracle x human factor)
  real_games.py          plays the four real sample games (competition data needed)
  testbed/               our own test set: 30 open-source games standing in for the hidden ones
  gate.py                eval gate: scores a build, stamps it, compares with the baseline
  calibration.json       current calibration
  baseline.json          current baseline
tests/                   action-format checks
kaggle/
  NOTEBOOK.md            how the notebooks are built, tested and submitted
  build_looks.py         makes a submission notebook from the base and our parts
  build_eval.py          makes a lab notebook: a build plays our test set on Kaggle's card
  RECONCILE.md           the real action format, and where the stand-in is simpler
```

## Quick start (PowerShell on Legends)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# play every stand-in game for 1 minute with the agent
python -m sim.play --agent agent.py --game all --minutes 1

# the gate: score this build and compare with eval/baseline.json
python eval/gate.py --minutes 2 --seeds 0,1,2,3,4,5,6,7 --jobs 8 --latency-ms 20

# action-format checks
python -m unittest discover -s tests

# try a game yourself
python -m sim.view --game dash_runner --minutes 2
```

Use `--latency-ms 20` for repeatable regression runs. Leave it off to charge the agent's
real thinking time, which matters once the coach is on.

## The coach (optional)

Off by default. To try it locally, run any OpenAI-compatible server with a small 4-bit
vision model on the 5060 Ti (llama.cpp server, vLLM or LM Studio), then:

```powershell
$env:KG_COACH_URL = "http://127.0.0.1:8000"
$env:KG_COACH_MODEL = "your-model-name"
python eval/gate.py --minutes 2
```

## Baseline (Dec 16, 2026, stand-in games, 2 min x 8 seeds)

| game | score |
|---|---|
| dash_runner | 0.122 |
| star_guard | 0.170 |
| lane_racer | 0.125 |
| pop_targets | 0.823 |
| gem_maze | 0.195 |
| odd_tile | 0.132 |
| **mean** | **0.261** |

The Dec 15 baseline (0.241, 3 seeds) used an action format the real harness does not
accept; see kaggle/RECONCILE.md. Three seeds are noisy (one lucky lane_racer run moved the
mean to 0.298), so compare builds on 8.

These are stand-in games, so the number only tracks progress between builds. It is not
a prediction of the Kaggle score.

## Our test set (stand-ins for the hidden games)

28 of the 32 competition games are hidden, so `eval/testbed/games.json` lists 30 open-source browser
games the agent was never built for. They run on the competition's own harness. The game files are not in
this repo; `testbed.py fetch` downloads them at pinned commits.

```powershell
python eval/testbed/testbed.py fetch --dest S:\src\Pavogani\kaggle-data\testbed
python eval/real_games.py --set testbed --games dev --minutes 2 --jobs 4        # while tuning
python eval/real_games.py --set testbed --games held_out --minutes 2 --jobs 4   # to check a finished change
```

The human reference scores are rough guesses. Compare builds with each other, over repeated runs; do not
read the mean as a leaderboard forecast.

Eleven games are held out. Seven of them (yurts, bubbles, battleboat, sokoban, hextris, boulderdash, darkroom) were added on
Dec 23, 2026: drawing paths, aiming, board turns, pushing boxes, a keyboard puzzle, digging and a text game, picked for
variety and not for our skills. Runekeeper and floppybird moved to dev the same day, because bugs were found on them. The
tables below are from the old split (17 dev, 6 held out), so do not compare them with new means.

The agent uses a fixed seed, so a repeated run gives nearly the same score. Set `KG_SEED` to a different number
for each repeat. Means at 2 minutes over seeds 1000, 2000, 3000 (Dec 16):

| Build | dev (17) | held out (6) |
|---|---|---|
| before reading the controls text properly | 0.056, 0.048, 0.041 | 0.043, 0.024, 0.051 |
| after | 0.074, 0.071, 0.046 | 0.057, 0.049, 0.057 |

Those runs are the old agent. The builds since then play the 17 dev games on Kaggle's card, 4 minutes each, one run
per lab (mean of the 17):

| Build | adds | labs | mean per lab |
|---|---|---|---|
| base copy | | 13, 14 | 0.208, 0.255 |
| 14 | speed fix, steering, flying, falling blocks, key re-press | 19, 20 | 0.275, 0.359 |
| 16 | mazes, paddles, runners | 23, 24 | 0.299, 0.346 |
| 19 | rooms with shooting, the "what kind" question | 25, 26 | 0.385, 0.385 |

**Read this with care.** The skills were written while looking at these dev games. From labs 13/14 to 25/26 the
games that match a skill rose far more than the others, whose change is small against the spread between runs.

**On the six held-out games no gain is shown** (4 minutes a game, one run each):

| Build | Lab | Mean of 6 | Mean of 4 | delta alone |
|---|---|---|---|---|
| untouched base | 27 | 0.147 | 0.220 | 0.46 |
| 21 | 28 | 0.186 | 0.262 | 0.64 |
| 21 again | 29 | 0.114 | 0.171 | 0.22 |
| 23 | 30 | 0.198 | 0.280 | 0.78 |

The mean of 4 leaves out floppybird and runekeeper, which were used to find bugs. The same build got 0.186 and 0.114, and
one game (delta) makes up the whole lead of build 23.

## Rules that shape the design

- Startup (model load, servers) must fit in 15 minutes; each decision must return
  within 90 seconds or that game ends at its best score so far.
- Internet off on Kaggle; 9-hour notebook limit; RTX Pro 6000 (96 GB) available.
- The public leaderboard includes the 4 sample games; the private one (which decides
  ranking) is 16 hidden games. Tune on the gate, not on the public score.
- Winning code must be released under MIT. Competition data may not be shared outside
  the team, so do not commit anything from the competition dataset to this repo.
