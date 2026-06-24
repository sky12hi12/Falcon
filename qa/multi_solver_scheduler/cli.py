from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_solver_config
from .features import extract_features
from .models import TaskRequest
from .scheduler import Scheduler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preview multi-solver assignments")
    parser.add_argument("datasets", nargs="+", help="Dataset names under the JSON root")
    parser.add_argument("--json-root", default="../../json")
    parser.add_argument("--config", default="solver_profiles.example.json")
    parser.add_argument("--deadline-ms", type=float)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    base_dir = Path(__file__).resolve().parent
    json_root = (base_dir / args.json_root).resolve()
    config_path = (base_dir / args.config).resolve()

    tasks = [
        TaskRequest(
            task_id=f"{dataset}-{index + 1}",
            features=extract_features(json_root / dataset),
            deadline_ms=args.deadline_ms,
        )
        for index, dataset in enumerate(args.datasets)
    ]
    profiles, states = load_solver_config(config_path)
    schedule = Scheduler(profiles, states).schedule(tasks)
    output = {
        "assignments": [
            {
                "task_id": assignment.task_id,
                "solver_id": assignment.solver_id,
                "score": round(assignment.score, 6),
                "predicted_tts_ms": round(
                    assignment.prediction.predicted_tts_ms, 3
                ),
                "predicted_success_probability": round(
                    assignment.prediction.predicted_success_probability, 6
                ),
                "predicted_queue_ms": round(
                    assignment.prediction.predicted_queue_ms, 3
                ),
            }
            for assignment in schedule.assignments
        ],
        "rejected": schedule.rejected,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

