"""Use the competition's protocol when it is installed, else the local stand-in."""
try:  # inside the Kaggle notebook, with the competition dataset attached
    from gga.protocol import Action, Observation, ToolSpec  # type: ignore  # noqa: F401
    USING_REAL_PROTOCOL = True
except Exception:  # local development
    from sim.protocol import Action, Observation, ToolSpec  # noqa: F401
    USING_REAL_PROTOCOL = False
