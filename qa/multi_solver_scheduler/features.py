from __future__ import annotations

import json
from pathlib import Path

from .models import ProblemFeatures


def extract_features(dataset_dir: str | Path) -> ProblemFeatures:
    path = Path(dataset_dir)
    with (path / "columns.json").open(encoding="utf-8") as file:
        columns = json.load(file)
    with (path / "Table.json").open(encoding="utf-8") as file:
        groups = json.load(file)

    num_variables = len(columns)
    num_constraints = len(groups)
    constraint_sizes = [sum(1 for value in group if value) for group in groups]
    nonzero_terms = sum(constraint_sizes)
    matrix_size = num_variables * num_constraints

    return ProblemFeatures(
        dataset=path.name,
        num_variables=num_variables,
        num_constraints=num_constraints,
        nonzero_terms=nonzero_terms,
        density=nonzero_terms / matrix_size if matrix_size else 0.0,
        mean_constraint_size=(
            nonzero_terms / num_constraints if num_constraints else 0.0
        ),
        max_constraint_size=max(constraint_sizes, default=0),
    )

