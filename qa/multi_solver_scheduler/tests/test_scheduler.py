from pathlib import Path

from multi_solver_scheduler.adapters import SolverResult
from multi_solver_scheduler.features import extract_features
from multi_solver_scheduler.history import HistoryRepository
from multi_solver_scheduler.models import SolverProfile, SolverState, TaskRequest
from multi_solver_scheduler.scheduler import Scheduler


ROOT = Path(__file__).resolve().parents[3]


def profile(solver_id: str, queue_bias: float = 0.0) -> SolverProfile:
    return SolverProfile(
        solver_id=solver_id,
        display_name=solver_id,
        max_variables=10000,
        parallel_capacity=1,
        base_runtime_ms=10 + queue_bias,
        runtime_per_variable_ms=0.01,
        runtime_density_factor=1.0,
        base_success_probability=0.8,
        success_size_decay=0.1,
        success_density_decay=0.1,
    )


def test_extract_features_from_existing_dataset():
    features = extract_features(ROOT / "json" / "test")
    assert features.num_variables == 3
    assert features.num_constraints == 2
    assert features.nonzero_terms == 4


def test_scheduler_avoids_congested_solver():
    task = TaskRequest("task-1", extract_features(ROOT / "json" / "test"))
    schedule = Scheduler(
        [profile("busy"), profile("free")],
        [
            SolverState("busy", estimated_queue_ms=10000),
            SolverState("free", estimated_queue_ms=0),
        ],
    ).schedule([task])
    assert schedule.assignments[0].solver_id == "free"


def test_scheduler_rejects_oversized_problem():
    task = TaskRequest("task-1", extract_features(ROOT / "json" / "test"))
    small = profile("small")
    small = SolverProfile(**{**small.__dict__, "max_variables": 2})
    schedule = Scheduler([small], [SolverState("small")]).schedule([task])
    assert "task-1" in schedule.rejected


def test_multiple_tasks_are_distributed_when_load_changes_score():
    tasks = [
        TaskRequest(f"task-{index}", extract_features(ROOT / "json" / "test"))
        for index in range(4)
    ]
    schedule = Scheduler(
        [profile("a"), profile("b")],
        [SolverState("a"), SolverState("b")],
    ).schedule(tasks)
    selected = {assignment.solver_id for assignment in schedule.assignments}
    assert selected == {"a", "b"}


def test_history_repository_records_normalized_result(tmp_path):
    task = TaskRequest("task-1", extract_features(ROOT / "json" / "test"))
    repository = HistoryRepository(tmp_path / "history.sqlite3")
    repository.initialize()
    repository.record(
        task,
        SolverResult(
            solver_id="solver-a",
            task_id=task.task_id,
            success=True,
            queue_ms=2.0,
            execution_ms=3.0,
            total_ms=5.0,
            feasible_rate=0.8,
            best_energy=0.0,
        ),
    )
    assert (tmp_path / "history.sqlite3").exists()
