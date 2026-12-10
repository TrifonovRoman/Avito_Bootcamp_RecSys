# Avito Bootcamp RecSys

Research scaffold for personalized item-to-item recommendations. No model or measured results yet.

## Setup

Python 3.12; `uv sync --dev`; `uv run pytest`.

Place catalog.parquet, history.parquet and requests.parquet in `data/raw/` locally. Never commit the provided datasets.

## Layout

- `src/recsys/`: reusable pipeline code (data, validation, retrieval, features, ranking, inference).
- `notebooks/`: EDA and exploratory experiments.
- `configs/`: experiment parameters.
- `scripts/`: reproducible entrypoints.
- `research/`: protocol and experiment ledger.
- `tests/`: correctness checks.
- `data/`, `artifacts/`, `submissions/`: local outputs.

See [research protocol](research/PROTOCOL.md). Final README must document validation, measured metrics, runtime, production design and exact reproduction command.
