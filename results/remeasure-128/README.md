# Re-measurement of the old models at 128 positions (v2 ticket 03)

These are the old fine-tuned models (v1 JSON, v1.5 DSL/JSON), evaluated again after fixing the eval input bug. The old eval kept the *start* of the prompt, so the command was cut off. The fixed eval keeps its *end*, as training did.

## Settings
- **Models:** the 7 final fine-tuned models in `outputs/models/` (`babyA`, `babyB`, and `v15/*`).
  - **Main table:** `v1-babyA-json`, `v1-babyB-json`, `v15-babyA-dsl-3`, `v15-babyB-dsl-3`.
  - **Extra table:** the other v1.5 trials.
- **Window:** 128 positions = 64 prompt tokens (left-truncated) + 64 new tokens. Greedy decoding, CPU, fp32, transformers 4.51.3, torch 2.1.2.
- **Splits:**
  - `eval`: the 961 official eval rows, which act as the test set;
  - `validation`: 871 rows (10% of train, seed 42, balanced by tool). Only v1.5 is run on it, since v1 trained on these rows.
- **Configs:** `experiments/configs/remeasure_128/`. Predictions are in `outputs/predictions/remeasure-128/` (not tracked).
- **Rescoring:** `python scripts/rescore_v1_v2.py`.

## Columns in `summary.csv`
- **`v1_*`:** the frozen v1 metrics (`metrics_v1`), on the first gold call only, as in the original report.
- **`v2_*`:** the v2 metrics (`metrics_v2`), against every gold call (321 of the 961 eval rows have 2–3).
  - `v2_tool_accuracy`: the first tool name in the raw output, parsed or not.
  - `v2_parse_rate`: counts only outputs that name real tools.
  - `v2_exact_call`: the whole call set is exact.
  - `*_lenient`: normalised argument matching.
- **`ceiling_*`:** the score of an oracle that emits the training target perfectly, after the model's tokenizer encode/decode round trip.
  - **`ceiling_v1_exact`** is the pure tokenizer ceiling (first call only). The old tokenizer lowercases text and drops `+`, `@` and `%`. In DSL, `%` is dropped from every percent-encoded value, so only rows with no arguments survive.
  - **`ceiling_v2_*`** is a combined ceiling. It adds the loss from the format: the old targets hold only the first gold call, so multi-call rows can never be exact under v2.
- **`table`:** `main`, `extra` or `reference`. The reference rows are:
  - **majority class:** always the most common training tool, no arguments;
  - **uniform random tool:** the exact expected value; arguments and exact call are 0 by construction;
  - **FunctionGemma zero-shot:** re-scored from its existing predictions. The input bug never affected them, and the official rerun is ticket 15. Under v2 every call it emitted counts, not just the first.

`per_tool.csv` and `by_tag.csv` (`single`/`multi`) break the v2 metrics down by tool and by row type.

## Reading notes
- **v1 vs v2 tool accuracy can differ a lot.** For example, `v1-babyA-json` scores 0.7% under v1 and 29.3% under v2.
  - v2 reads the first tool name from the raw text even when the output does not parse (D-02c). v1 needs a full parse.
  - 47% of BabyA-JSON's first names are invented tools, so the v2 number is not evidence of real routing skill.
- **FunctionGemma emits many calls:** 2,595 over 961 rows, against 1,283 gold calls. v2 counts all of them, so its exact call is 22.9% under v2 against 49.6% under v1.

## Comparison with `docs/understanding/06_fixed_eval_results.md`
v1 metrics (parse / function / argument exact / exact), 06 doc → now:

| Model | 06 doc | Now |
|---|---|---|
| BabyA JSON | 3.2 / 0.6 / 0.1 / 0 | 3.5 / 0.7 / 0.0 / 0.0 |
| BabyB JSON | 17.7 / 13.8 / 0 / 0 | 16.5 / 13.0 / 0.0 / 0.0 |
| BabyA DSL-3 | 60.8 / 0.3 / 8.6 / 0 | 59.9 / 0.3 / 7.8 / 0.0 |
| BabyB DSL-3 | 96.0 / 48.0 / 3.0 / 2.1 | 95.6 / 47.9 / 3.1 / 2.2 |

The gaps are up to 1.2 pp, larger than the ±0.3 pp tolerance in D-03f. Checks run:
- **The model inputs are identical** to the 06 method (HF `truncation_side="left"`) on all 961 rows, for both tokenizers.
- **Generation is deterministic.** Outputs are identical at 1, 4 and 16 CPU threads, and on CPU vs GPU (961/961 for BabyB JSON).
- **Today's environment reproduces the April predictions.** Re-running the original right-truncation eval for BabyB JSON matches `outputs/predictions/babyB-eval.jsonl` on 961/961 rows.
- **The models are unchanged** since April.

The 06 numbers came from an uncommitted worktree that no longer exists, so their exact code can't be checked. The numbers here can be reproduced from committed code. The conclusions stay the same: BabyB-DSL picks about 48% of tools correctly, against a 22% majority floor, and BabyA stays near zero.
