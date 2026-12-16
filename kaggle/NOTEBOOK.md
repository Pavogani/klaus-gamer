# Kaggle submission notebook

Cell layout for a submission, following the competition's Data tab (read Dec 15, 2026).
Nothing here runs until you've joined the competition and attached its dataset.

## Public score versus final rank

The public board averages 16 games, 4 of them the sample games. The private board, which
decides the rank, has none of the sample games. The 0.429 public notebook plays those four
with scripted solvers. If the solvers score about 1.0 (their authors' local result), its
average on the 12 hidden public games is about (0.429 x 16 - 4) / 12 = 0.24. Compare builds
on that hidden-game figure, not on the headline score.

## Before the first run

1. Join the competition and accept the rules (your step), and phone-verify your Kaggle account
   if Kaggle asks, so GPU notebooks work.
2. Upload this repo's `klaus_gamer/` folder as a private Kaggle dataset, for example
   `klaus-gamer-src`. Re-upload a new version after each change you want to submit.
3. In a new notebook: attach the competition dataset and `klaus-gamer-src`. Settings:
   internet **off**, accelerator **RTX Pro 6000** only if the coach is on (CPU is enough
   for the model-free agent).

## Cell 1: copy the agent package next to agent.py

```python
import shutil, glob, os
src = glob.glob("/kaggle/input/klaus-gamer-src*/klaus_gamer")[0]
shutil.copytree(src, "/kaggle/working/klaus_gamer", dirs_exist_ok=True)
print(os.listdir("/kaggle/working/klaus_gamer"))
```

## Cell 2 (optional): start the coach model server

Only when you turn the coach on. Must finish, with everything else before the
server listens, inside the 15-minute startup limit.

```python
# Example with vLLM; model weights attached as a Kaggle model, internet off.
import subprocess, time, os
MODEL_DIR = "/kaggle/input/YOUR-VISION-MODEL"   # set to the attached model's folder
proc = subprocess.Popen([
    "python", "-m", "vllm.entrypoints.openai.api_server",
    "--model", MODEL_DIR, "--served-model-name", "coach",
    "--port", "8000", "--max-model-len", "8192", "--gpu-memory-utilization", "0.85",
], stdout=open("/kaggle/working/vllm.log", "w"), stderr=subprocess.STDOUT)
os.environ["KG_COACH_URL"] = "http://127.0.0.1:8000"
os.environ["KG_COACH_MODEL"] = "coach"
for _ in range(120):          # wait up to 10 minutes for the server
    try:
        import urllib.request
        urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2)
        break
    except Exception:
        time.sleep(5)
```

## Cell 3: write agent.py

```python
%%writefile /kaggle/working/agent.py
import os, sys
sys.path.insert(0, "/kaggle/working")
from klaus_gamer.agent import Agent  # noqa: F401
```

## Cell 4: serve it (last cell, unconditionally)

Exactly as the Data tab gives it:

```python
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
server = GGAInferenceServer()
server.run()
```

Then **Save & Run All**, open the version viewer and click **Submit to Competition**.
The score takes about 6 hours to appear. Log the version's code SHA and the gate's
proxy score next to it (`eval/results/` holds the gate side).
