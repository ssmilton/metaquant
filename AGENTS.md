# Repository Guidelines

## Project Structure & Module Organization
- Core logic lives in `core/` (config, DuckDB data access, model registry/runner, backtest engine, evaluation utilities).
- Models reside under `models/<author>/<model_name>/` with a `model.json` manifest and executable (e.g., `run_model.py`).
- Experiments/config live in `experiments/` and `config/`; data artifacts in `data/`.
- Tests are in `tests/`; docs, examples, and scripts sit in `docs/`, `examples/`, and `scripts/`.

## Build, Test, and Development Commands
- Create env: `uv venv .venv && uv pip install -e .` (editable install).
- List models: `quantfw list-models`.
- Backtest: `quantfw backtest --model-id <id> --tickers AAPL,MSFT --start-date 2020-01-01 --end-date 2020-12-31 --params '{"lookback_days":30}'`.
- Init DuckDB schema: `quantfw init-db --config config/base.yaml`.
- Tests: `uv run pytest` (add `-k <pattern>` to filter).

## Coding Style & Naming Conventions
- Python 3.11+, Black-like formatting (4-space indent), prefer type hints and dataclasses where helpful.
- Keep model manifests in JSON, runner code in Python, and avoid non-ASCII unless already present.
- Name models as `models/<author>/<descriptive_name>_v<major>`; use snake_case for files/functions.
- For CLI flags and params, mirror existing patterns (`--tickers-file`, `--start-date`, `--params '{"..."}'`).

## Testing Guidelines
- Use `pytest`; place new tests in `tests/` mirroring module paths.
- Name tests `test_<unit>.py` and functions `test_<behavior>()`.
- When adding a model, prefer lightweight unit tests for factor calculations and signal outputs; larger backtests can live under `experiments/`.

## Commit & Pull Request Guidelines
- Commit messages: concise imperative summaries (e.g., “Add AI-backed portfolio construction model”).
- Keep commits scoped; avoid bundling unrelated experiment artifacts unless requested.
- PRs should include: brief description, linked issue/task, how to run tests, and any relevant output paths (e.g., `data/<model>.duckdb`).
- If touching runtime or manifest schema, call it out explicitly and note any new dependencies in `requirements.txt`.

## Security & Configuration Tips
- Do not commit secrets; use environment vars for API keys (e.g., `OPENAI_API_KEY`, `OPENAI_BASE_URL`).
- DuckDB writes should stay isolated per model (`data/<model_id>.duckdb`); common market data (`data/metaquant.duckdb`) is read-only during backtests.
