# Reconcile with the real harness

`sim/protocol.py` and `sim/inputs.py` stand in for `gga/protocol.py`. On Dec 16, 2026
they were corrected from public sources: the two official starter notebooks
(`martynaplomecka/gga-starter-*`) and the public 0.429 notebook (`ozertuu/gga-agent-0-429`).
The competition files themselves were still blocked (rules not accepted on the account).

The first build's `sequence` format was wrong. On the corrected harness that build scores
0.011 with most actions refused, so treat any refused action as a bug: the gate now fails on one.

## Seen in working public notebooks

| What | Format |
|---|---|
| `obs.image` | JPEG bytes |
| `obs.frames`, `obs.history` | lists of `(elapsed_s, jpeg)`, oldest first |
| `obs.frame` | game frame number |
| `obs.info` | `description`, `controls`, `width`, `height`; some code also reads `game_id`, `fps`, `grid_frames` |
| `obs.last_action` | dict: `tool`, `ok`, `frame`, `error`, and `dropped` (items with a `code` such as `reload` or `relaunch`) |
| `sequence` | `{"steps": [{"keys", "buttons", "x", "y", "duration_ms"}]}`: each step is the whole input state; `duration_ms` 0 on the last step holds it until the next action |
| `click`, `move` | `x`, `y` |
| `press_key` | `key` |
| `drag` | `x1`, `y1`, `x2`, `y2` |
| `wait` | `duration_ms`, `release_inputs` |

## Still to check in gga/protocol.py

| Check | Our assumption |
|---|---|
| State after a sequence whose last step has a non-zero duration | stays down; our macros always end with an explicit release |
| Keys held by a sequence when a different tool replies | stay down until released |
| `scroll` params | `x`, `y`, `delta_y` |
| `hold_keys`, `press_key` `duration_ms` | accepted (our macros don't use them) |
| `NAMED_KEYS` | the list in `sim/protocol.py` |
| `dropped` codes `reload` / `relaunch` | the game restarted; the agent does not handle this yet |

Then:

1. Run one sample game locally with the official runner, from the dataset root:
   `GGA_HEADLESS=1 python -m gga.game --game off_line --agent path/to/klaus-gamer/agent.py --minutes 1`
   (needs `pip install playwright==1.60.0 pillow` and `playwright install chromium`).
2. Watch for refused actions in `obs.last_action`: each one is a parameter mismatch.
3. Update `sim/protocol.py` and `sim/inputs.py` to match, so the stand-in games stay
   faithful, then rerun `python eval/calibrate.py` and `python eval/gate.py --update-baseline`.
