# Tokenizer comparison (v2 ticket 09)

Trained on `outputs/corpora/tokenizer_T1.txt` (16,661,644 B, sha256 `57562e7b5435d744…`). Chosen: **bytebpe8k** (G09-1). 16k and 8k+digits are for this table only; `old` is the v1 tokenizer of old A and B (identical files). Rows: 9,654 total, validation 871, eval 961.

## Hard gate (G09-6)

| Check | bytebpe8k | bytebpe16k | bytebpe8k_digits | old |
|---|---|---|---|---|
| **Gate passed** | **yes** | **yes** | **yes** | no |
| Byte symbols missing (of 256) | 0 | 0 | 0 | 166 |
| Adversarial strings round trip | 14/14 | 14/14 | 14/14 | 1/14 |
| Argument values round trip (14,878 distinct) | 100.00% | 100.00% | 100.00% | 3.92% |
| Validation + eval prompts (tool list on/off) and targets round trip | 100.00% | 100.00% | 100.00% | 7.79% |
| Boundary consistency (all rows × 2 formats × tool list on/off) | 100.00% | 100.00% | 100.00% | 100.00% |
| Special-token problems | none | none | none | <|doc|> is not a special token |

## Report-only numbers (G09-7)

| Measure | bytebpe8k | bytebpe16k | bytebpe8k_digits | old |
|---|---|---|---|---|
| Vocab size | 8,000 | 16,000 | 8,000 | 8,000 |
| Tokens/char: command | 0.255 | 0.245 | 0.285 | 0.347 |
| Tokens/char: prompt_v2 | 0.288 | 0.281 | 0.354 | 0.402 |
| Tokens/char: json_v2 | 0.268 | 0.260 | 0.301 | 0.548 |
| Tokens/char: func_v1 | 0.303 | 0.291 | 0.345 | 0.496 |
| Tokens/char: prose | 0.270 | 0.248 | 0.269 | 0.260 |
| Prompt+target+EOS max / p99 (json_v2) | 367 / 204 | 340 / 195 | 389 / 230 | 551 / 328 |
| Rows over 512 (json_v2) | 0 | 0 | 0 | 1 |
| Prompt+target+EOS max / p99 (func_v1) | 359 / 196 | 332 / 188 | 381 / 222 | 507 / 285 |
| Rows over 512 (func_v1) | 0 | 0 | 0 | 0 |
| Exact-match ceiling validation/json_v2 | 100.00% | 100.00% | 100.00% | 16.30% |
| Exact-match ceiling validation/func_v1 | 100.00% | 100.00% | 100.00% | 15.27% |
| Exact-match ceiling eval/json_v2 | 100.00% | 100.00% | 100.00% | 15.71% |
| Exact-match ceiling eval/func_v1 | 100.00% | 100.00% | 100.00% | 15.09% |
| Copy consistency (json_v2) | 30.43% | 30.33% | 35.21% | 42.95% |
| Copy consistency (func_v1) | 30.40% | 30.31% | 35.18% | 42.95% |

Copy consistency: share of argument values (found verbatim in the command and quoted in the target) that get the same token ids in both places. It is lower for the new tokenizers because they keep the space: in the command a value follows a space (`␣j·ane`), in the target a quote (`j·ane`), so the first token differs. The old tokenizer's `Strip` normalizer happens to hide this for values at the start of a pre-token. The model has to learn that mapping; the round trip is unaffected.

Exact-match ceiling: `metrics_v2` `exact_call` when every gold target is passed through encode → decode and scored as the prediction. The ticket's "about 30%" for the old tokenizer was measured on the v1 single-call `json_v1` targets; the v2 targets hold every call and are compact JSON or function-style, so more rows contain a character the old tokenizer loses.

Prose: 2,000 random paragraphs of `B_pretrain.txt` (seed 0); part of that text is also in the tokenizer corpus.

## Example splits

`jane.doe@corp.com` (␣ = space):

- bytebpe8k: `j · ane · . · do · e · @ · corp · . · com` · after a space: `␣j · ane · . · do · e · @ · corp · . · com`
- bytebpe16k: `j · ane · . · do · e · @ · corp · . · com` · after a space: `␣j · ane · . · do · e · @ · corp · . · com`
- bytebpe8k_digits: `j · ane · . · do · e · @ · corp · . · com` · after a space: `␣j · ane · . · do · e · @ · corp · . · com`
- old: `j · ane · . · do · e · c · or · p · . · com` · after a space: `j · ane · . · do · e · c · or · p · . · com`

`+1 555-234-9876` (␣ = space):

- bytebpe8k: `+ · 1 · ␣555 · - · 2 · 34 · - · 9876` · after a space: `␣+ · 1 · ␣555 · - · 2 · 34 · - · 9876`
- bytebpe16k: `+ · 1 · ␣555 · - · 234 · - · 9876` · after a space: `␣+ · 1 · ␣555 · - · 234 · - · 9876`
- bytebpe8k_digits: `+ · 1 · ␣ · 5 · 5 · 5 · - · 2 · 3 · 4 · - · 9 · 8 · 7 · 6` · after a space: `␣+ · 1 · ␣ · 5 · 5 · 5 · - · 2 · 3 · 4 · - · 9 · 8 · 7 · 6`
- old: `1 · ␣5 · 5 · 5 · - · 2 · 3 · 4 · - · 9 · 8 · 7 · 6` · after a space: `1 · ␣5 · 5 · 5 · - · 2 · 3 · 4 · - · 9 · 8 · 7 · 6`

`2025-06-05T15:00:00` (␣ = space):

- bytebpe8k: `2025 · - · 06 · - · 05 · T · 15 · : · 00 · : · 00` · after a space: `␣2025 · - · 06 · - · 05 · T · 15 · : · 00 · : · 00`
- bytebpe16k: `2025 · - · 06 · - · 05 · T · 15 · : · 00 · : · 00` · after a space: `␣2025 · - · 06 · - · 05 · T · 15 · : · 00 · : · 00`
- bytebpe8k_digits: `2 · 0 · 2 · 5 · - · 0 · 6 · - · 0 · 5 · T · 1 · 5 · : · 0 · 0 · : · 0 · 0` · after a space: `␣ · 2 · 0 · 2 · 5 · - · 0 · 6 · - · 0 · 5 · T · 1 · 5 · : · 0 · 0 · : · 0 · 0`
- old: `2 · 0 · 2 · 5 · - · 0 · 6 · - · 0 · 5 · t · 1 · 5 · : · 00 · : · 00` · after a space: `2 · 0 · 2 · 5 · - · 0 · 6 · - · 0 · 5 · t · 1 · 5 · : · 00 · : · 00`

## Saved tokenizer

`outputs/tokenizer/bytebpe8k` — `tokenizer.json` sha256 `42c5f5eb129076b822f8f4ed7d0a47731b6bccace3b1226b1960d9ecdd740620`.
Special tokens: `<|endoftext|>`, `<pad>`, `<|doc|>` (EOS = `<|endoftext|>`, no BOS).
