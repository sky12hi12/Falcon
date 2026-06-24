# Multi-Solver Scheduler Prototype

This directory is an independent prototype. It does not modify or import
`Falcon2.py` or the existing vendor scripts.

## Current Scope

- Extract task features from the existing `json/<dataset>` format.
- Represent solver capabilities and live state with a common model.
- Predict runtime, queue time, success probability, TTS, and cost.
- Assign multiple tasks while considering solver capacity and assigned load.
- Persist normalized execution history in SQLite.
- Provide a common adapter boundary for future real solver integrations.

The values in `solver_profiles.example.json` are placeholders for scheduler
development. They are not vendor benchmark results.

## Preview a Schedule

Run from this directory:

```bash
cd qa/multi_solver_scheduler
PYTHONPATH=.. ../../v1/bin/python -m multi_solver_scheduler.cli \
  ChengRW100 ChengRW1000 ChengRW10000 twitter10000
```

The command only previews assignments. It does not call external solver APIs.

## Tests

Run from this directory:

```bash
PYTHONPATH=.. ../../v1/bin/pytest -q tests
```

## Proposed Real-Solver Integration

Implement one `SolverAdapter` per service:

- `DWaveAdapter`
- `AmplifyAEAdapter`
- `FujitsuDAAdapter`
- `ToshibaSQBMAdapter`
- `HitachiAdapter`

Each adapter should own credentials, parameter conversion, queue-state
collection, result normalization, retry behavior, and cancellation.

Do not put API tokens in source files. Use environment variables or a secret
manager. Existing files are intentionally left unchanged.

## Data Collection Before Model Training

The baseline predictor is intentionally transparent and configurable. Replace
its placeholder coefficients after collecting comparable runs for every
solver. Record at least:

- Task features and solver parameters
- Submission, queue, execution, response, verification, and total times
- Actual sample count and feasible sample count
- Best energy and objective gap when known
- Error type and retry count

Train runtime and success-probability models separately per solver. Retain the
rule-based predictor as a fallback when history is sparse or stale.

## Next Integration Boundary

The existing `Falcon2.py` combines problem preparation, solver execution, and
verification. Real integration can initially copy its preparation and
verification behavior into this directory. No existing file needs modification
for that approach.
