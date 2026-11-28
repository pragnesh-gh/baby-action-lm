"""Write the v2 run configs to outputs/configs/v2/ (git-ignored).

Groups:
  smoke/     2 small runs on the old models (3 epochs, 2048 train rows). They check the resume.
  grid/      the full lineup, 38 runs. Without --lr, the learning_rate of these runs is null and
             loading them raises an error. Run again with --lr.

The new A/B/C models and the random-init models (one for each seed) are expected in outputs/pretrain/.
Change NEW or RANDOM_INIT if they are saved elsewhere.

Usage (repo root): python scripts/make_v2_configs.py [--lr 3e-4]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

OUT = Path("outputs/configs/v2")
EXCLUSIONS = "outputs/data_report/exclusions.json"
OLD = {"oldA": "../Assignments/Main/models/babyA/final/final", "oldB": "../Assignments/Main/models/babyB/final/final"}
NEW = {x: f"outputs/pretrain/{x}/final" for x in ("newA", "newB", "newC")}
RANDOM_INIT = "outputs/pretrain/random-init-s{seed}"
ROPE_X4 = {"type": "linear", "factor": 4.0}
FORMATS = ("json_v2", "func_v1")
SEEDS = (1, 2, 3)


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
    """Return two small runs on the old models.

    ROPE_X4 extends the context of the old models from 128 to 512 tokens.
    """
    common = {
        "num_train_epochs": 3,
        "train_limit": 2048,
        "eval_limit": 256,
        "runs_root": "runs/smoke",
        "rope_scaling": ROPE_X4,
    }
    return [
        run("smoke-oldA-json_v2", OLD["oldA"], "json_v2", 1, 1e-4, **common),
        run("smoke-oldB-func_v1", OLD["oldB"], "func_v1", 1, 1e-4, **common),
    ]


def each_format_and_seed(model: str, base: str, lr: float | None, **extra) -> list[dict]:
    """One run per format and seed, named ``<model>-<format>-s<seed>``; ``{seed}`` in ``base`` becomes the seed."""
    return [
        run(f"{model}-{fmt}-s{seed}", base.format(seed=seed), fmt, seed, lr, **extra)
        for fmt in FORMATS
        for seed in SEEDS
    ]


def grid(lr: float | None) -> list[dict]:
    """Return the full lineup in run order: main, old reference, random-init, C, tool-list ablation."""
    return (
        each_format_and_seed("newA", NEW["newA"], lr)
        + each_format_and_seed("newB", NEW["newB"], lr)
        + each_format_and_seed("oldA512", OLD["oldA"], lr, rope_scaling=ROPE_X4)
        + each_format_and_seed("oldB512", OLD["oldB"], lr, rope_scaling=ROPE_X4)
        + each_format_and_seed("random", RANDOM_INIT, lr)
        + each_format_and_seed("newC", NEW["newC"], lr)
        + [run(f"newB-tools-{fmt}-s1", NEW["newB"], fmt, 1, lr, include_tool_list=True) for fmt in FORMATS]
    )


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
    write("grid", grid(args.lr))


if __name__ == "__main__":
    main()
