from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .adapters import SolverResult
from .models import TaskRequest


class HistoryRepository:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)

    def initialize(self) -> None:
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS solver_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    solver_id TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    queue_ms REAL NOT NULL,
                    execution_ms REAL NOT NULL,
                    total_ms REAL NOT NULL,
                    feasible_rate REAL NOT NULL,
                    best_energy REAL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def record(self, task: TaskRequest, result: SolverResult) -> None:
        features_json = json.dumps(task.features.__dict__, sort_keys=True)
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO solver_runs (
                    task_id, dataset, solver_id, features_json, success,
                    queue_ms, execution_ms, total_ms, feasible_rate, best_energy
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.task_id,
                    task.features.dataset,
                    result.solver_id,
                    features_json,
                    int(result.success),
                    result.queue_ms,
                    result.execution_ms,
                    result.total_ms,
                    result.feasible_rate,
                    result.best_energy,
                ),
            )

