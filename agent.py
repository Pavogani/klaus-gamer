"""Entry point with the shape the competition expects: a module defining `Agent`.

Locally:  python -m sim.play --agent agent.py --game all --minutes 1
On Kaggle: the notebook copies the package next to /kaggle/working/agent.py (see kaggle/).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from klaus_gamer.agent import Agent  # noqa: E402,F401
