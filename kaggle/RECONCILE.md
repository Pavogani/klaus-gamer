# Reconcile with the real harness (first job after joining)

`sim/protocol.py` and `sim/inputs.py` were written from the Data tab's description,
before the competition files could be downloaded. Once the dataset is attached, check
these against `gga/protocol.py` and fix whatever differs. Each item names the file
that depends on it.

| Check in gga/protocol.py | Our assumption | Depends on it |
|---|---|---|
| `Observation.image` type | JPEG bytes (perception also accepts base64 text, PIL, numpy) | `klaus_gamer/perception.py: decode` |
| `obs.frames` / `obs.history` types | lists of JPEG bytes | `perception.py: _motion` |
| `obs.info` keys | `description`, `controls`, `remaining_s`, `width`, `height` | `agent.py: _new_game`, `perception.py` |
| `obs.elapsed_s` | seconds since this game started | `agent.py: step` (new-game detection) |
| `obs.last_action` shape | dict with `ok` and `reason` | not used yet |
| `sequence` params | `{"steps": [{"tool", "params", "delay_ms"}]}` | `macros.py: seq, tap, hold, click` |
| `press_key` params | `key`, optional `duration_ms` | `macros.py: tap` |
| `hold_keys` params | `keys` (list), `duration_ms` | `macros.py: hold` |
| `click` params | `x`, `y` (viewport pixels) | `macros.py: click` |
| Key names | `ArrowLeft` ... `Space`, `Enter`, single characters | `controls.py` |

Then:

1. Run one sample game locally with the official runner, from the dataset root:
   `GGA_HEADLESS=1 python -m gga.game --game off_line --agent path/to/klaus-gamer/agent.py --minutes 1`
   (needs `pip install playwright==1.60.0 pillow` and `playwright install chromium`).
2. Watch for refused actions in `obs.last_action`: each one is a parameter mismatch.
3. Update `sim/protocol.py` and `sim/inputs.py` to match, so the stand-in games stay
   faithful, then rerun `python eval/calibrate.py` and `python eval/gate.py --update-baseline`.
4. Read the two official starter notebooks and the 0.429 public notebook for anything
   the Data tab left out (sequence format, tool limits, timing quirks).
