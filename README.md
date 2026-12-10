# BabyActionLM

BabyActionLM is a Neural Networks for NLP project about mobile tool-call parsing with very small language models. It tests whether additional pretraining data helps a tiny language model adapt to structured mobile actions.

The project is a simulated NLP experiment. It does not execute actions on an Android device.

## Project pipeline

BabyA and BabyB were pretrained from scratch as preliminary models for this project using LLaMA training code adapted from the course materials. BabyA used an approximately 2 MB corpus and BabyB an approximately 20 MB corpus, both assembled from cleaned public-domain Project Gutenberg texts. The two models use the same small LLaMA-style architecture and a shared 8,000-token tokenizer trained on the union of both corpora.

BabyActionLM uses those pretrained models as initialization and fine-tunes them on `google/mobile-actions`. This second training stage teaches the models to map natural-language phone commands to structured tool calls. The final evaluation compares the fine-tuned BabyA and BabyB models with zero-shot `functiongemma:270m`.

## Final report

The submitted ACL-style report is available at [BabyActionLM_ProjectReport.pdf](BabyActionLM_ProjectReport.pdf). Its LaTeX source is included in `main.tex`, `sections/`, and `references/`.

## Versions in the code

The code and the `results/` folders name the work by version.

| Code and results | What it is | Best exact call |
| --- | --- | ---: |
| v1 and v1.5 | The coursework models old A and old B (BabyA, BabyB): a 128-token window and a short fine-tuning protocol. v1 uses JSON targets; v1.5 adds `key=value` targets (called DSL in the code). | 0.00 to 0.02 |
| v2, old A/B at 512 | The same two models with a 512-token window (linear RoPE scaling), the v2 prompt and targets, and the v2 protocol. | 0.15 |
| v2, new A/B/C | A new byte-level tokenizer and three newly pretrained models, compared with untrained (random-init) models. | 0.74 |

FunctionGemma 270M reaches 0.61 zero-shot. The v1 and v1.5 numbers come from `results/remeasure-128/`: the old models scored again after the eval fix. The table under "Reported evaluation results" below is the first v1 result, from before that fix.

The v2 results are in `results/`: the tables and figures in `results/v2/tables/` and `results/v2/figures/`, one row per fine-tuning run in `results/grid/run_index.csv`, and the learning-rate sweep, the tokenizer, the corpora and the FunctionGemma rerun in `results/lr_sweep/`, `results/tokenizer/`, `results/corpora/` and `results/functiongemma_v2/`. The v2 code is in `src/babyactionlm/`, `scripts/` and `pretraining/pretrain.py`.

## Experiment

- Pretraining data: approximately 2 MB for BabyA and 20 MB for BabyB from Project Gutenberg
- Fine-tuning and evaluation data: `google/mobile-actions`
- Official metadata split: 8,693 training rows and 961 evaluation rows
- Models: project-specific BabyA and BabyB pretrained checkpoints
- Reference baseline: zero-shot `functiongemma:270m` through Ollama native tool calling
- Targets: compact JSON, plus a flatter DSL diagnostic
- Metrics: parse rate, function accuracy, argument exact match, and complete tool-call exact match

### Reported evaluation results

| Model | Parse rate | Function accuracy | Argument exact match | Tool-call exact match |
| --- | ---: | ---: | ---: | ---: |
| BabyA JSON | 0.0187 | 0.0031 | 0.0000 | 0.0000 |
| BabyB JSON | 0.3559 | 0.0531 | 0.0000 | 0.0000 |
| FunctionGemma 270M | 0.9813 | 0.7097 | 0.5099 | 0.4964 |
| BabyA DSL | 0.3632 | 0.0000 | 0.0937 | 0.0000 |
| BabyB DSL | 0.1145 | 0.0083 | 0.0250 | 0.0073 |

The main finding is modest: BabyB produces more parseable outputs and more correct function names than BabyA under the JSON setup, but neither Baby model is reliable enough to act as a phone controller. FunctionGemma is substantially stronger.

## Repository layout

- `src/babyactionlm/` - dataset, formatting, training, evaluation, baseline, and analysis code
- `tests/` - unit tests for the core pipeline
- `experiments/configs/` - configurations used for training and evaluation
- `pretraining/` - BabyA/B pretraining notebooks and corpus-preparation provenance
- `results/` - curated summary CSVs, figures, and qualitative examples
- `main.tex`, `sections/`, `references/` - report source
- `docs/` - project scope, experiment decisions, and run history

Raw datasets, model checkpoints, raw predictions, and generated caches are intentionally excluded from Git. The source used to pretrain BabyA/B is documented under `pretraining/`; the experiment configs point to locally generated Hugging Face checkpoint directories.

## Setup

The experiments were run with Python 3.11 in a Conda environment named `gpu-base`.

```powershell
conda --no-plugins run -n gpu-base python -m pip install -r requirements.txt
conda --no-plugins run -n gpu-base python -m pip install -e .
conda --no-plugins run -n gpu-base pytest -q
```

The checkpoint paths in `experiments/configs/` may need to be adjusted to match the local location of the generated BabyA/B base models. See `pretraining/README.md` for their training code, data provenance, and model settings.

## Main commands

```powershell
# Fine-tune BabyA and BabyB
conda --no-plugins run -n gpu-base python -m babyactionlm.train experiments/configs/babyA.yaml
conda --no-plugins run -n gpu-base python -m babyactionlm.train experiments/configs/babyB.yaml

# Evaluate the fine-tuned checkpoints
conda --no-plugins run -n gpu-base python -m babyactionlm.evaluate experiments/configs/evaluate_babyA.yaml
conda --no-plugins run -n gpu-base python -m babyactionlm.evaluate experiments/configs/evaluate_babyB.yaml

# Run the FunctionGemma reference baseline
ollama pull functiongemma:270m
conda --no-plugins run -n gpu-base python -m babyactionlm.ollama_baseline experiments/configs/functiongemma_zero_shot.yaml

# Rebuild curated tables and plots
conda --no-plugins run -n gpu-base python -m babyactionlm.analysis
```
