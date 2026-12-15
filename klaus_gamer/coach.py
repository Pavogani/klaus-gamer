"""Optional slow "coach": a vision-language model behind an OpenAI-compatible server.

It runs on a background thread and never blocks a decision. Every few seconds it
looks at the brief and the current frame and suggests a genre and a strategy name;
the agent treats that as a boost to the bandit, not an order.

On Kaggle, start vLLM or SGLang on localhost in the notebook (inside the 15-minute
startup) and set KG_COACH_URL. Locally, point it at any OpenAI-compatible server
(llama.cpp, vLLM, LM Studio) on the 5060 Ti with a small 4-bit vision model.
With KG_COACH_URL unset, the coach is off and the agent plays without it.
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.request

PROMPT = """You are coaching a game-playing agent that cannot pause the game.
Game brief: {brief}
Controls: {controls}
Strategies available: {macros}
Look at the screenshot. Reply with JSON only:
{{"genre": "<one word>", "macro": "<one of the strategies>", "why": "<max 12 words>"}}"""


class NullCoach:
    enabled = False

    def submit(self, *_a, **_k):
        pass

    def latest(self):
        return None

    def reset(self):
        pass


class HttpCoach:
    enabled = True

    def __init__(self, url: str, model: str, period_s: float = 3.0, timeout_s: float = 20.0):
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.model, self.period_s, self.timeout_s = model, period_s, timeout_s
        self._lock = threading.Lock()
        self._busy = False
        self._last_sent = -1e9
        self._advice = None
        self.calls = self.failures = 0

    def reset(self):
        with self._lock:
            self._advice = None
            self._last_sent = -1e9

    def latest(self):
        with self._lock:
            return self._advice

    def submit(self, jpeg_bytes: bytes, brief: str, controls: str, macros: list, now: float):
        with self._lock:
            if self._busy or now - self._last_sent < self.period_s:
                return
            self._busy, self._last_sent = True, now
        threading.Thread(target=self._run, args=(jpeg_bytes, brief, controls, macros),
                         daemon=True).start()

    def _run(self, jpeg_bytes, brief, controls, macros):
        try:
            img = base64.b64encode(jpeg_bytes).decode()
            body = {
                "model": self.model, "temperature": 0.0, "max_tokens": 80,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": PROMPT.format(brief=brief, controls=controls,
                                                           macros=", ".join(macros))},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
                ]}],
            }
            req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                text = json.loads(r.read())["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", text, re.S)
            advice = json.loads(m.group(0)) if m else None
            if advice and advice.get("macro") in macros:
                with self._lock:
                    self._advice = {**advice, "t": time.time()}
            self.calls += 1
        except Exception:
            self.failures += 1
        finally:
            with self._lock:
                self._busy = False


def make_coach():
    url = os.environ.get("KG_COACH_URL")
    if not url:
        return NullCoach()
    return HttpCoach(url, os.environ.get("KG_COACH_MODEL", "default"),
                     float(os.environ.get("KG_COACH_PERIOD_S", "3.0")))
