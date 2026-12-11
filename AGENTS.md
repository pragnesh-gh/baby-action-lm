# BabyActionLM

Research question: can BabyLM-style pretraining help a very small language model turn mobile commands into tool calls (the Mobile Actions dataset)? This is an NLP experiment on simulated phone actions, not an Android app.

## Tickets

The v2 work follows 17 tickets, kept as GitHub issues. Each ticket records the grilled decisions and ends with a done note.

## Running

- Run from the repo root with `PYTHONPATH=src`, `HF_HUB_OFFLINE=1` and `USE_TF=0`. Run the tests with `python -m pytest -q`.
- The configs in `experiments/configs/` write to tracked `results/*.csv`. For trial runs, set `summary_path`, `per_tool_path` and `raw_predictions_path` to a scratch directory.

## Git

- Commit finished work to the current branch. Push only when the user explicitly asks.
- Commit only code, tests, configs, docs, small result CSVs and report figures. `.gitignore` already covers data, models, checkpoints and outputs.
