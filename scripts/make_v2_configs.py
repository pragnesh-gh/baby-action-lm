"""Write the v2 run configs to outputs/configs/v2/ (git-ignored).

Groups:
  smoke/     2 small runs on the old models (3 epochs, 2048 train rows) at the final LR.
             They check the resume and the LR transfer.
  lr_sweep/  new B, function-style, seed 1, LR in {5e-5, 1e-4, 3e-4, 1e-3}, and an edge check at 3e-3.
             The edge check is necessary because 1e-3 is the best LR at the top edge of the sweep.
  grid/      the full lineup, 44 runs (38, then the 6-run low-data comparison). Without --lr, the
             learning_rate of these runs is null and loading them raises an error. Run again with --lr.

pretraining/pretrain.py writes the new A/B/C models and the random-init models (one for each seed)
to outputs/models/pretrain_v2/.

Usage (repo root): python scripts/make_v2_configs.py [--lr 3e-4]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

OUT = Path("outputs/configs/v2")
EXCLUSIONS = "outputs/data_report/exclusions.json"
OLD = {"oldA": "../Assignments/Main/models/babyA/final/final", "oldB": "../Assignments/Main/models/babyB/final/final"}
NEW = {x: f"outputs/models/pretrain_v2/{x}/final" for x in ("newA", "newB", "newC")}
RANDOM_INIT = "outputs/models/pretrain_v2/random-init-s{seed}"
ROPE_X4 = {"type": "linear", "factor": 4.0}
FORMATS = ("json_v2", "func_v1")
SEEDS = (1, 2, 3)
SWEEP_LRS = (5e-5, 1e-4, 3e-4, 1e-3)
EDGE_LRS = (3e-3,)
FINAL_LR = 1e-3
LOW_DATA_SUBSET = {"n": 1000, "seed": 42}


def run(name: str, base: str, fmt: str, seed: int, lr: float | None, **extra) -> dict:
    """Return one config dict. RunConfig supplies the protocol defaults."""
    return {
        "run_name": name,
        "base_model_dir": base,
        "target_format": fmt,
        "train_seed": seed,
        "learning_rate": lr,
        "exclusions_path": EXCLUSIONS,
        **extra,
    }


def smoke() -> list[dict]:
    """Return two small runs on the old models at FINAL_LR, the best LR of the sweep and the edge check.

    ROPE_X4 extends the context of the old models from 128 to 512 tokens.
    The run name contains the LR, so the names do not collide with smoke runs at other LRs.
    """
    common = {
        "num_train_epochs": 3,
        "train_limit": 2048,
        "eval_limit": 256,
        "runs_root": "runs/smoke",
        "rope_scaling": ROPE_X4,
    }
    return [
        run(f"smoke-oldA-json_v2-lr{FINAL_LR:g}", OLD["oldA"], "json_v2", 1, FINAL_LR, **common),
        run(f"smoke-oldB-func_v1-lr{FINAL_LR:g}", OLD["oldB"], "func_v1", 1, FINAL_LR, **common),
    ]


def lr_sweep() -> list[dict]:
    """Return the sweep: new B, function-style, seed 1, four LRs, full 25 epochs, then the edge check.

    Add 1e-2 to EDGE_LRS only if 3e-3 is the best LR.
    """
    return [run(f"sweep-newB-func_v1-s1-lr{lr:g}", NEW["newB"], "func_v1", 1, lr) for lr in SWEEP_LRS + EDGE_LRS]


def each_format_and_seed(model: str, base: str, lr: float | None, **extra) -> list[dict]:
    """One run per format and seed, named ``<model>-<format>-s<seed>``; ``{seed}`` in ``base`` becomes the seed."""
    return [
        run(f"{model}-{fmt}-s{seed}", base.format(seed=seed), fmt, seed, lr, **extra)
        for fmt in FORMATS
        for seed in SEEDS
    ]


def grid(lr: float | None) -> list[dict]:
    """Return the full lineup in run order: main, old reference, random-init, C, tool-list ablation, low-data."""
    return (
        each_format_and_seed("newA", NEW["newA"], lr)
        + each_format_and_seed("newB", NEW["newB"], lr)
        + each_format_and_seed("oldA512", OLD["oldA"], lr, rope_scaling=ROPE_X4)
        + each_format_and_seed("oldB512", OLD["oldB"], lr, rope_scaling=ROPE_X4)
        + each_format_and_seed("random", RANDOM_INIT, lr)
        + each_format_and_seed("newC", NEW["newC"], lr)
        + [run(f"newB-tools-{fmt}-s1", NEW["newB"], fmt, 1, lr, include_tool_list=True) for fmt in FORMATS]
        + low_data(lr)
    )


def low_data(lr: float | None) -> list[dict]:
    """Return the low-data comparison: new B vs random-init on 1,000 train rows, function-style, seeds 1-3.

    All low-data runs use the same fixed subset.
    """
    bases = [("newB", NEW["newB"], seed) for seed in SEEDS]
    bases += [("random", RANDOM_INIT.format(seed=seed), seed) for seed in SEEDS]
    return [
        run(f"lowdata-{model}-func_v1-s{seed}", base, "func_v1", seed, lr, train_subset=dict(LOW_DATA_SUBSET))
        for model, base, seed in bases
    ]


def write(group: str, configs: list[dict]) -> None:
    """Write one YAML per config, prefixed with its order so a glob runs them in order."""
    folder = OUT / group
    folder.mkdir(parents=True, exist_ok=True)
    for index, config in enumerate(configs, start=1):
        path = folder / f"{index:02d}-{config['run_name']}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"{group}: {len(configs)} configs in {folder}")


def main() -> None:
    """Write all groups."""
    parser = argparse.ArgumentParser(description="Write the v2 run configs.")
    parser.add_argument("--lr", type=float, default=None, help="LR chosen by the sweep (ticket 12)")
    args = parser.parse_args()
    write("smoke", smoke())
    write("lr_sweep", lr_sweep())
    write("grid", grid(args.lr))


if __name__ == "__main__":
    main()
