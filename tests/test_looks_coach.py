"""The coach changes of build 22 (kaggle/coachfix.py) in a built notebook, against a pretend model server.

    python tests/test_looks_coach.py <notebook.ipynb> <folder with the gga package>
"""
import json
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_looks_controllers import LOADER  # noqa: E402

GOOD = "SCREEN: a ship\nPLAN: shoot\nMODE: live\nACT: hold ArrowLeft 200\nCODE:\n```python\ndef control(s):\n    return 'hold ArrowLeft'\n```"
CUT = GOOD[:GOOD.index("    return")]
BAD = GOOD.replace("return 'hold ArrowLeft'", "return open('x')")
think = lambda b: b["chat_template_kwargs"]["enable_thinking"]


def talk(ns, replies, turns=0):
    """Runs one coach call; replies = [(content, finish_reason)]. -> (answer, requests, conversation)."""
    sent, left = [], list(replies)

    def post(self, body, timeout):
        sent.append(json.loads(json.dumps(body)))
        out, why = left.pop(0)
        return {"message": {"content": out, "reasoning_content": "hm"}, "finish_reason": why}, {"prompt_tokens": 9, "completion_tokens": 9}
    ns["_cf_post0"] = post
    convo = ns["CoachConvo"]()
    convo.turns = turns
    out = ns["FlashNextBackend"]("http://x", "m")._converse(convo, "sys", [], "text", "SCREEN:", 1000)
    assert not left, "a reply was not asked for"
    assert getattr(ns["_cf_now"], "full", None) is None
    return out, sent, convo


def test_first_reply(ns):
    full = ns["COACH_THINK"] + 1000
    out, sent, convo = talk(ns, [(GOOD, "stop")])
    assert [b["max_tokens"] for b in sent] == [1600] and think(sent[0]) and out == GOOD and convo.turns == 1
    _, sent, _ = talk(ns, [(GOOD, "stop")], turns=1)
    assert [b["max_tokens"] for b in sent] == [full]                        # all later replies as before
    out, sent, convo = talk(ns, [(CUT, "length"), (GOOD, "stop")])          # cut off in its code: again, full budget, thinking
    assert [b["max_tokens"] for b in sent] == [1600, full] and think(sent[1]) and out == GOOD
    assert convo.turns == 1 and len(convo.messages) == 2                    # the cut reply is not kept
    assert sent[0]["messages"] == sent[1]["messages"]
    out, sent, _ = talk(ns, [("", "length"), (GOOD, "stop")])               # only thoughts so far: the quick reply without thinking
    assert not think(sent[1]) and sent[1]["max_tokens"] == 1000 and out == GOOD
    out, sent, _ = talk(ns, [("", "length"), (CUT, "length"), (GOOD, "stop")])      # ... and that one cut off
    assert [b["max_tokens"] for b in sent] == [1600, 1000, full] and think(sent[2]) and out == GOOD
    _, sent, _ = talk(ns, [(CUT, "length"), (CUT, "length"), (GOOD, "stop")])       # cut off twice: the old way out, no endless asking
    assert [b["max_tokens"] for b in sent] == [1600, full, 1000]
    _, sent, _ = talk(ns, [(CUT, "length"), (GOOD, "stop")], turns=3)
    assert not think(sent[1])                                               # later replies keep the old way out


def request(ns, q, el):
    system, finish, *rest = q._plan_request({"description": "x", "controls": "Arrow keys move."}, el, "")
    return system, finish()[1], rest


def agent(ns):
    q = ns["QwenAgent"]()
    q.last_elapsed = 0.0
    q._plan_images = lambda el: []
    q.prev_small = ns["np"].zeros((54, 96), "float32")
    return q


def test_prompt(ns):
    q = agent(ns)
    q._plan_images = lambda el: [(el, _jpeg(ns))]
    system, text, rest = request(ns, q, 1.0)
    assert ns["CF_RULE"] in system and ns["CF_QUICK"] in text and "REPAIR" not in text
    assert rest[-1] is q.convo and rest[1] == "SCREEN:"
    q.convo.turns = 1
    system2, text, _ = request(ns, q, 9.0)
    assert system2 == system and ns["CF_QUICK"] not in text                 # the same system text: the server's cache stays good


def _jpeg(ns):
    from PIL import Image
    b = ns["io"].BytesIO()
    Image.new("RGB", (640, 480), (20, 30, 60)).save(b, "JPEG")
    return b.getvalue()


def test_repair(ns):
    due = ns["cf_due"]
    q = agent(ns)
    q._plan_images = lambda el: [(el, _jpeg(ns))]
    assert not due(q, 0.0)
    q.last_elapsed = 10.0
    q._ctl_advice(BAD)                                                      # rejected
    assert q.ctl is None and due(q, 10.2) and due(q, 19.0) and not due(q, 21.0)
    _, text, _ = request(ns, q, 10.2)
    assert "REPAIR" in text and "rejected" in text
    assert not due(q, 10.4)                                                 # asked once for each failure
    q.last_elapsed = 14.0
    q._ctl_advice(BAD)
    assert due(q, 14.2)                                                     # second try
    q.last_elapsed = 18.0
    q._ctl_advice(BAD)
    assert not due(q, 18.2)                                                 # no third: the regular time
    q.last_elapsed = 30.0
    q._ctl_advice(GOOD)
    assert q.ctl is not None and q.ctl.on and not due(q, 30.2)
    q._ctl_stop("error: x", 31.0, drop=True)                                # accepted, but it broke at once: still in a row
    assert q.ctl is None and not due(q, 31.2)
    q.last_elapsed = 40.0
    q._ctl_advice(GOOD)
    assert not due(q, 46.0)                                                 # it ran for more than 5 s ...
    q._ctl_stop("error: x", 47.0, drop=True)
    assert due(q, 47.2)                                                     # ... so a failure now is asked about at once
    q._new_game()
    assert not due(q, 47.4)
    q.last_elapsed = 60.0
    q._ctl_advice(GOOD)
    q._ctl_advice(BAD)                                                      # rejected while the old one plays
    assert q.ctl.on and not due(q, 60.2)
    q._ctl_stop("menu", 61.0)                                               # an ordinary stop is no failure
    assert not due(q, 61.2)


def test_step_asks_at_once(ns):
    """The whole step: with a regular request just made, a rejection leads to a new request, a quiet game does not."""
    for fail in (False, True):
        q, asked = agent(ns), []
        ns["MANAGER"].ready = lambda: True
        bg = ns["BACKGROUND_COACH"]
        bg.available = lambda: True
        done = types.SimpleNamespace(done=lambda: True, result=lambda: "SCREEN: x\nMODE: live\nACT: wait 50\nCODE: none")
        bg.start = lambda r: asked.append(r) or done
        obs = lambda t: types.SimpleNamespace(image=_jpeg(ns), elapsed_s=t, last_action={"ok": True}, frames=[],
                                              info={"controls": "Arrow keys move.", "description": "x", "width": 640, "height": 480})
        for k in range(1, 6):
            q.step(obs(0.2 * k), [])
        n = len(asked)
        if fail:
            q._ctl_advice(BAD)
        for k in range(6, 12):
            q.step(obs(0.2 * k), [])
        assert n == 1 and len(asked) - n == int(fail), (fail, n, len(asked))


if __name__ == "__main__":
    os.environ["NB"] = sys.argv[1]
    sys.path.insert(0, sys.argv[2])
    ns = {"__name__": "nbagent"}
    exec(compile(LOADER, "nbagent", "exec"), ns)
    for t in (test_first_reply, test_prompt, test_repair, test_step_asks_at_once):
        t(ns)
        print(t.__name__, "ok")
