# The real harness and our stand-in

Compared with `gga/protocol.py` (API 1.3) on Dec 16, 2026, after the competition files were
downloaded and checksummed. The files stay outside this repo: competition data may not be
shared outside the team.

The agent plays all four sample games on the real harness with no refused actions. A refused
action is always a bug, so the gate fails on one.

## Confirmed

| What | Format |
|---|---|
| `obs.image` | JPEG bytes |
| `obs.frames`, `obs.history` | lists of `(elapsed_s, jpeg)`, oldest first |
| `obs.last_action` | `tool, ok, error, received_frame, run_frame, wall_latency_s, frame, replaced, dropped, notice`; `{}` before a game's first reply |
| `dropped` codes `reload` / `relaunch` | the game restarted; the agent looks for its start screen again |
| `obs.info` | `description, controls, remaining_s, width, height, fps, grid_frames, ...`; `game_id, title, genre` only for the four samples |
| `sequence` | `{"steps": [{"keys", "buttons", "x", "y", "duration_ms" or "duration_frames"}]}`, 1 to 200 steps, each the whole input state |
| `press_key` | `key`, optional `hold_ms` |
| `hold_keys` | `keys`, `duration_ms` |
| `click` / `move` | `x`, `y` (`click`: optional `button`) |
| `drag` | `x`, `y`, `x2`, `y2`, optional `hold_ms`, `button` |
| `scroll` | `x`, `y`, `dy`, optional `dx` |
| `wait` | `duration_ms`, optional `release_inputs` |
| Unknown parameters | refused |

## Where the stand-in is still simpler

| Real harness | Stand-in |
|---|---|
| A reply must arrive within 3 frames (150 ms) to count at the next decision point | rounds our thinking time up to whole frames |
| Durations round to the nearest frame, cumulatively | each step rounds up |
| Held inputs are let go 10 s after a program ends | held until the next reply |
| At most 8 keys in a step; `scroll` refused while Control or Meta is down | not checked |
| `duration_frames`, `obs.held`, `obs.program` | not offered |

## Running the real games

```powershell
.venv\Scripts\python.exe -m pip install playwright==1.60.0
$env:PLAYWRIGHT_SKIP_BROWSER_GC = "1"     # keep other projects' browsers
.venv\Scripts\python.exe -m playwright install chromium
$env:GGA_DATA = "S:\src\Pavogani\kaggle-data\generalist-gaming-agent\data"
.venv\Scripts\python.exe eval\real_games.py --minutes 10 --jobs 3
```

The official runner needs Linux, so `eval/real_games.py` drives the same `Game` class
directly. Kaggle keeps its score readers private; the scores shown are our own readings, for
comparing builds only. CaveBots has no reading.
