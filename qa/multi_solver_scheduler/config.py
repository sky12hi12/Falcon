from __future__ import annotations

import json
from pathlib import Path

from .models import SolverProfile, SolverState


def load_solver_config(path: str | Path) -> tuple[list[SolverProfile], list[SolverState]]:
    with Path(path).open(encoding="utf-8") as file:
        config = json.load(file)
    profiles = [SolverProfile(**item) for item in config["profiles"]]
    states = [SolverState(**item) for item in config["states"]]
    return profiles, states

