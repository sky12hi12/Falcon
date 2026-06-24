from __future__ import annotations

import math

from .models import Prediction, SolverProfile, SolverState, TaskRequest


def required_runs(success_probability: float, target_probability: float) -> float:
    if success_probability <= 0:
        return math.inf
    if success_probability >= 1 or target_probability <= success_probability:
        return 1
    return math.ceil(
        math.log(1 - target_probability) / math.log(1 - success_probability)
    )


class PerformancePredictor:
    """Transparent baseline model to be replaced by history-trained models later."""

    def predict(
        self,
        task: TaskRequest,
        profile: SolverProfile,
        state: SolverState,
        additional_queue_ms: float = 0.0,
    ) -> Prediction:
        features = task.features
        reason = self._infeasible_reason(task, profile, state)
        if reason:
            return Prediction(
                task_id=task.task_id,
                solver_id=profile.solver_id,
                feasible=False,
                reason=reason,
                predicted_success_probability=0.0,
                predicted_runtime_ms=math.inf,
                predicted_queue_ms=math.inf,
                predicted_tts_ms=math.inf,
                predicted_cost=math.inf,
            )

        runtime_ms = (
            profile.base_runtime_ms
            + profile.runtime_per_variable_ms * features.num_variables
            + profile.runtime_density_factor
            * features.density
            * max(features.num_variables, 1)
        )
        queue_ms = max(0.0, state.estimated_queue_ms + additional_queue_ms)

        size_ratio = features.num_variables / max(profile.max_variables, 1)
        success_probability = profile.base_success_probability
        success_probability *= math.exp(-profile.success_size_decay * size_ratio)
        success_probability *= math.exp(
            -profile.success_density_decay * features.density
        )
        success_probability *= 1 - min(max(state.recent_error_rate, 0.0), 1.0)
        success_probability = min(max(success_probability, 0.000001), 0.999999)

        runs = required_runs(
            success_probability, task.target_success_probability
        )
        tts_ms = queue_ms + runtime_ms * runs
        cost = profile.cost_per_run * runs

        reason = None
        if success_probability < task.minimum_success_probability:
            reason = "predicted success probability is below the task minimum"
        elif task.deadline_ms is not None and tts_ms > task.deadline_ms:
            reason = "predicted TTS exceeds the task deadline"
        elif task.max_cost is not None and cost > task.max_cost:
            reason = "predicted cost exceeds the task budget"

        return Prediction(
            task_id=task.task_id,
            solver_id=profile.solver_id,
            feasible=reason is None,
            reason=reason,
            predicted_success_probability=success_probability,
            predicted_runtime_ms=runtime_ms,
            predicted_queue_ms=queue_ms,
            predicted_tts_ms=tts_ms,
            predicted_cost=cost,
        )

    @staticmethod
    def _infeasible_reason(
        task: TaskRequest, profile: SolverProfile, state: SolverState
    ) -> str | None:
        if not profile.enabled:
            return "solver is disabled"
        if not state.available:
            return "solver is unavailable"
        if task.features.num_variables > profile.max_variables:
            return "problem exceeds solver variable capacity"
        return None

