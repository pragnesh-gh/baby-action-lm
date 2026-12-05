# FunctionGemma zero-shot rerun (v2 ticket 15)

This folder holds the files for one model, `functiongemma:270m` (Ollama digest `7c19b650…`, GGUF Q8_0), run zero-shot on all 961 rows of the official eval split.

- `summary.csv` has the ticket 02 summary metrics: one row for all rows and one for each subset (single, multi, relative-only date).
- `metadata.json` records the model tag, digest, quantization, Ollama version, server build, command line and decoding settings.
- `outputs/eval/functiongemma-270m/zero_shot/eval/` (not committed) holds the raw `predictions.jsonl` and the full `metrics.json`, which also has per-tool results and the confusion matrix. The breakdown of the relative-only rows below was counted from `predictions.jsonl`.
- To rerun: `python -m babyactionlm.functiongemma --curate`. It takes about 6 minutes on an RTX 3050 Ti, and two runs gave byte-identical output.

## Results (eval, n = 961)

| subset | n | tool acc. | exact call | call F1 | arg exact (matched calls) |
|---|---:|---:|---:|---:|---:|
| all | 961 | 0.933 | 0.610 | 0.677 | 0.746 |
| single-call | 640 | 0.941 | 0.702 | 0.716 | 0.752 |
| multi-call | 321 | 0.919 | 0.427 | 0.639 | 0.739 |
| relative-only date | 71 | 0.901 | 0.042 | 0.335 | 0.411 |

- Every generation ended on a stop token (`no_eos_rate` 0).
- 15 rows got a reply in plain text, a refusal or a clarifying question, instead of a call.
- The old v1 run, rescored under v2 metrics in ticket 03, had exact call 0.229. It used a different prompt: no date line and a JSON-only instruction.

## What to keep in mind when comparing with BabyActionLM

- **Size.** FunctionGemma has about 268M parameters. The BabyActionLM models have about 2.5M, roughly 100 times fewer.
- **Training.** FunctionGemma is zero-shot here: no Mobile Actions fine-tuning. The BabyActionLM models are fine-tuned on the Mobile Actions train split.
- **Prompt.** FunctionGemma gets its native chat format:
  - The developer turn holds the row's own developer text, with the date and weekday in the dataset's wording, followed by native declarations of the row's tools.
  - The user turn holds the command.

  The BabyActionLM models get the v2 plain-text prompt (date line and command) and answer in JSON or function-call style. FunctionGemma answers in its own `call:name{k:<escape>v<escape>}` format, which we parse and score with the same metrics.
- **Relative dates.** FunctionGemma rarely works out "tomorrow" or "next Monday" from the date line: exact call is 0.04 on those rows. Of the 71 relative-only rows:
  - 3 are exact;
  - on 32 the tools and every other argument are right and only `datetime` is wrong;
  - on 24 the set of tools is wrong;
  - on 12 other arguments are also wrong (11 of them together with `datetime`).

## Runtime: why not `ollama.chat`

Ollama 0.40.21, the version installed, does not serve this model correctly. We checked this at the token level:

1. When Ollama turns tokens into text it drops the `<escape>` token the model writes around string values. Its parser then reads `+359 888 123 456` as the number `359` and `2025-…` as `2025`.
2. Ollama ignores `<start_function_response>`, one of the stop tokens declared in the GGUF (`eos_token_ids = [<eos>, <start_function_response>, <end_of_turn>]`). Generation therefore runs on, emitting invented calls, until `num_predict` runs out. This is the "hang" that was seen earlier.
3. The GGUF does not set `tokenizer.ggml.add_space_prefix = false`. llama.cpp therefore puts a space before every text fragment that follows a special token, so the model sees ` user` where Gemma's own tokenizer gives `user`.

The rerun therefore uses the `llama-server` binary that ships with Ollama:

- It loads the same model blob, checked by SHA-256 in `metadata.json`, with the space prefix turned off (`--override-kv`).
- It uses greedy decoding with no prompt cache, and stops on the GGUF's stop tokens.
- It decodes with special tokens kept, and parses the calls with an escape-aware parser.

The prompt comes from a port of Ollama's own FunctionGemma renderer. With Ollama's extra default instruction line switched on, the port reproduces Ollama's prompt: the same length in characters, 3,049 on row 0, and the same token count on all 61 sampled rows. The rerun leaves that line out, because the dataset's developer text already gives the instruction.
