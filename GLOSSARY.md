# BabyActionLM

Can BabyLM-style pretraining help a very small language model turn phone commands into tool calls? These are the words the experiment, the tickets and the report use.

## Models

**Base model**:
A pretrained (or random-init) model before fine-tuning; for a pretrained model, its last pretraining epoch (25).
_Avoid_: final, best base, backbone

**Snapshot**:
A saved copy of a base model at a fixed pretraining epoch (5, 10, 15, 20, 25).
_Avoid_: checkpoint (reserved for fine-tuning), save

**Checkpoint**:
A saved copy of a fine-tuned model at the end of a fine-tuning epoch.
_Avoid_: snapshot

**Best checkpoint**:
The fine-tuning checkpoint with the lowest validation loss; the headline model of a run. The **last checkpoint** (epoch 25) is reported beside it.
_Avoid_: best model, selected model

**Old model**:
A model from the v1 experiments (old tokenizer, 128-token window), named old A and old B.
_Avoid_: v1 model, babyA, babyB

**New model**:
A model pretrained for v2 on the shared byte-level tokenizer at a 512-token window: new A, new B, new C.
_Avoid_: v2 model

**Random-init baseline**:
A base model with the new models' architecture and tokenizer but no pretraining; one per fine-tuning seed.
_Avoid_: scratch model, untrained model

## Pretraining data

**Corpus A / B / C**:
The pretraining text of new A (3 Gutenberg novels), new B (20 Gutenberg books) and new C (B's size, about half the books swapped for modern prose, web text and speech transcripts).
_Avoid_: dataset A

**Paragraph**:
One non-empty line of a corpus that is not a document marker; the unit the validation split is drawn from.
_Avoid_: row, sample

**Block**:
A fixed 512-token window of packed corpus text that pretraining trains on.
_Avoid_: chunk, sequence

## Fine-tuning and evaluation

**Target format**:
How a tool call is written as text: JSON (a list of name/arguments objects) or function-style (`tool(k="v")`).
_Avoid_: output format, DSL

**Validation split**:
Held-out data used to pick and monitor models, never to report final scores.
_Avoid_: dev split, dev set

**Low-data comparison**:
Fine-tuning new B and the random-init baseline on a small fixed subset of the training rows, to show whether pretraining helps when fine-tuning data is scarce.
_Avoid_: data-efficiency ablation
