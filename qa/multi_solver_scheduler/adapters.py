from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .models import SolverState, TaskRequest


@dataclass(frozen=True)
class SolverResult:
    solver_id: str
    task_id: str
    success: bool
    queue_ms: float
    execution_ms: float
    total_ms: float
    feasible_rate: float
    best_energy: float | None
    raw_result: Any = None


class SolverAdapter(ABC):
    """Boundary for D-Wave, Amplify AE, Fujitsu, Toshiba, and Hitachi."""

    solver_id: str

    @abstractmethod
    def health(self) -> SolverState:
        raise NotImplementedError

    @abstractmethod
    def solve(self, task: TaskRequest, prepared_problem: Any) -> SolverResult:
        raise NotImplementedError


class MockSolverAdapter(SolverAdapter):
    def __init__(self, state: SolverState) -> None:
        self.solver_id = state.solver_id
        self._state = state

    def health(self) -> SolverState:
        return self._state

    def solve(self, task: TaskRequest, prepared_problem: Any) -> SolverResult:
        raise RuntimeError("MockSolverAdapter does not submit jobs to real services")

