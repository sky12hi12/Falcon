from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class ProblemFeatures:
    dataset: str
    num_variables: int
    num_constraints: int
    nonzero_terms: int
    density: float
    mean_constraint_size: float
    max_constraint_size: int


@dataclass(frozen=True)
class TaskRequest:
    task_id: str
    features: ProblemFeatures
    target_success_probability: float = 0.99
    minimum_success_probability: float = 0.10
    deadline_ms: float | None = None
    max_cost: float | None = None
    priority: int = 50
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SolverProfile:
    solver_id: str
    display_name: str
    max_variables: int
    parallel_capacity: int
    base_runtime_ms: float
    runtime_per_variable_ms: float
    runtime_density_factor: float
    base_success_probability: float
    success_size_decay: float
    success_density_decay: float
    cost_per_run: float = 0.0
    enabled: bool = True


@dataclass(frozen=True)
class SolverState:
    solver_id: str
    available: bool = True
    estimated_queue_ms: float = 0.0
    recent_error_rate: float = 0.0
    active_jobs: int = 0
    measured_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


@dataclass(frozen=True)
class Prediction:
    task_id: str
    solver_id: str
    feasible: bool
    reason: str | None
    predicted_success_probability: float
    predicted_runtime_ms: float
    predicted_queue_ms: float
    predicted_tts_ms: float
    predicted_cost: float


@dataclass(frozen=True)
class Assignment:
    task_id: str
    solver_id: str
    score: float
    prediction: Prediction
    estimated_start_ms: float
    estimated_finish_ms: float


@dataclass(frozen=True)
class Schedule:
    assignments: tuple[Assignment, ...]
    rejected: dict[str, tuple[str, ...]]

