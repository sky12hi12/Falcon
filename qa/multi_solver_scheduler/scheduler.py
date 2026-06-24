from __future__ import annotations

from dataclasses import dataclass

from .models import Assignment, Schedule, SolverProfile, SolverState, TaskRequest
from .predictor import PerformancePredictor


@dataclass(frozen=True)
class SchedulingPolicy:
    tts_weight: float = 0.40
    queue_weight: float = 0.25
    failure_weight: float = 0.25
    cost_weight: float = 0.10
    load_penalty_weight: float = 0.15


class Scheduler:
    def __init__(
        self,
        profiles: list[SolverProfile],
        states: list[SolverState],
        policy: SchedulingPolicy | None = None,
        predictor: PerformancePredictor | None = None,
    ) -> None:
        self.profiles = {profile.solver_id: profile for profile in profiles}
        self.states = {state.solver_id: state for state in states}
        self.policy = policy or SchedulingPolicy()
        self.predictor = predictor or PerformancePredictor()

    def schedule(self, tasks: list[TaskRequest]) -> Schedule:
        assignments: list[Assignment] = []
        rejected: dict[str, tuple[str, ...]] = {}
        reserved_work_ms = {solver_id: 0.0 for solver_id in self.profiles}

        ordered_tasks = sorted(
            tasks,
            key=lambda task: (
                -task.priority,
                task.deadline_ms if task.deadline_ms is not None else float("inf"),
                -task.features.num_variables,
            ),
        )

        for task in ordered_tasks:
            predictions = []
            reasons = []
            for solver_id, profile in self.profiles.items():
                state = self.states.get(solver_id, SolverState(solver_id=solver_id))
                capacity = max(profile.parallel_capacity, 1)
                additional_queue = reserved_work_ms[solver_id] / capacity
                prediction = self.predictor.predict(
                    task, profile, state, additional_queue
                )
                if prediction.feasible:
                    predictions.append(prediction)
                else:
                    reasons.append(f"{solver_id}: {prediction.reason}")

            if not predictions:
                rejected[task.task_id] = tuple(reasons)
                continue

            scales = {
                "tts": max(p.predicted_tts_ms for p in predictions) or 1.0,
                "queue": max(p.predicted_queue_ms for p in predictions) or 1.0,
                "cost": max(p.predicted_cost for p in predictions) or 1.0,
            }

            def score(prediction):
                profile = self.profiles[prediction.solver_id]
                capacity = max(profile.parallel_capacity, 1)
                load = reserved_work_ms[prediction.solver_id] / capacity
                load_scale = max(scales["tts"], 1.0)
                return (
                    self.policy.tts_weight
                    * prediction.predicted_tts_ms
                    / scales["tts"]
                    + self.policy.queue_weight
                    * prediction.predicted_queue_ms
                    / scales["queue"]
                    + self.policy.failure_weight
                    * (1 - prediction.predicted_success_probability)
                    + self.policy.cost_weight
                    * prediction.predicted_cost
                    / scales["cost"]
                    + self.policy.load_penalty_weight * load / load_scale
                )

            selected = min(predictions, key=score)
            selected_score = score(selected)
            estimated_start_ms = selected.predicted_queue_ms
            estimated_finish_ms = selected.predicted_tts_ms
            assignments.append(
                Assignment(
                    task_id=task.task_id,
                    solver_id=selected.solver_id,
                    score=selected_score,
                    prediction=selected,
                    estimated_start_ms=estimated_start_ms,
                    estimated_finish_ms=estimated_finish_ms,
                )
            )
            reserved_work_ms[selected.solver_id] += selected.predicted_runtime_ms

        return Schedule(assignments=tuple(assignments), rejected=rejected)

