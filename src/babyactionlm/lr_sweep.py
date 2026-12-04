"""Choose the fine-tuning learning rate from the LR sweep (ticket 12).

Usage (repo root, PYTHONPATH=src HF_HUB_OFFLINE=1 USE_TF=0):
    python -m babyactionlm.lr_sweep runs/sweep-newB-func_v1-s1-lr* --output-dir outputs/lr_sweep
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, NamedTuple, Sequence

from babyactionlm.files import write_csv
from babyactionlm.run_dir import best_epoch, epoch_number, is_complete, load_run_config, read_selection

TIE_TOLERANCE = 0.01

Curves = dict[float, dict[int, float]]


class SweepError(ValueError):
    """A sweep run that cannot be used: not complete, or a second run with the same LR."""


class Sweep(NamedTuple):
    """The result of ``choose_lr``: the choice (the content of choice.json), each LR's raw curve and run name.

    ``curves`` maps each LR to its curve, ``{epoch: validation loss}``.
    """

    choice: dict[str, Any]
    curves: Curves
    names: dict[float, str]


def choose_lr(run_dirs: Sequence[str | Path], tolerance: float = TIE_TOLERANCE) -> Sweep:
    """Read the finished sweep runs and choose the LR.

    The score of each LR is its best-epoch validation loss. Every LR within ``tolerance`` (relative,
    default 1%) of the lowest score is a tie, and the function chooses the lowest tied LR. NaN/inf epochs are ignored;
    an LR with no finite loss at all is diverged and never chosen. Raises SweepError if a run is
    not complete or two runs share an LR, and ValueError if every run diverged.
    """
    curves, names = _load_sweep(run_dirs)
    finite = _finite_curves(curves)
    if not finite:
        raise ValueError("every sweep run diverged (no finite validation loss)")
    best = {lr: best_epoch(losses) for lr, losses in finite.items()}
    score = {lr: losses[best[lr]] for lr, losses in finite.items()}
    lowest_lr = min(score, key=lambda lr: score[lr])
    tied = sorted(lr for lr in score if score[lr] <= score[lowest_lr] * (1 + tolerance))
    chosen = tied[0]
    choice = {
        "learning_rate": chosen,
        "best_val_loss": score[chosen],
        "best_epoch": best[chosen],
        "lowest_loss_learning_rate": lowest_lr,
        "tied_learning_rates": tied,
        "tie_tolerance": tolerance,
        "diverged_learning_rates": sorted(set(curves) - set(finite)),
        "runs": {_lr_key(lr): names[lr] for lr in sorted(curves)},
    }
    return Sweep(choice, curves, names)


def _load_sweep(run_dirs: Sequence[str | Path]) -> tuple[Curves, dict[float, str]]:
    """Read each run's LR (config.yaml) and validation curve (selection.json)."""
    curves: Curves = {}
    names: dict[float, str] = {}
    for run_dir in map(Path, run_dirs):
        if not is_complete(run_dir):
            raise SweepError(f"{run_dir}: run is not complete (no selection.json)")
        config = load_run_config(run_dir / "config.yaml")
        if config.learning_rate in curves:
            raise SweepError(f"{run_dir}: LR {config.learning_rate} already given by {names[config.learning_rate]}")
        selection = read_selection(run_dir)
        curves[config.learning_rate] = {
            epoch_number(name): float(loss) for name, loss in selection["val_loss_by_epoch"].items()
        }
        names[config.learning_rate] = config.run_name
    return curves, names


def _finite_curves(curves: Curves) -> Curves:
    """Drop NaN/inf epochs; drop an LR entirely if none of its epochs is finite."""
    kept = {lr: {epoch: loss for epoch, loss in losses.items() if math.isfinite(loss)} for lr, losses in curves.items()}
    return {lr: losses for lr, losses in kept.items() if losses}


def _lr_key(lr: float) -> str:
    """Return the LR as written in the table and choice.json, e.g. ``0.0001`` or ``5e-05``."""
    return f"{lr:g}"


def _write_table(path: Path, curves: Curves, names: dict[float, str], chosen: float) -> None:
    """One row per LR: best epoch and its loss, last-epoch loss, and whether it was chosen."""
    rows = []
    for lr in sorted(curves):
        losses = curves[lr]
        best, last = best_epoch(losses), max(losses)
        rows.append(
            {
                "learning_rate": _lr_key(lr),
                "run_name": names[lr],
                "best_epoch": best,
                "best_val_loss": f"{losses[best]:.6f}",
                "last_epoch": last,
                "last_val_loss": f"{losses[last]:.6f}",
                "chosen": "yes" if lr == chosen else "no",
            }
        )
    write_csv(path, rows)


def _write_curves_csv(path: Path, curves: Curves) -> None:
    """The full validation curves in long format (learning_rate, epoch, val_loss), for the appendix."""
    rows = [
        {"learning_rate": _lr_key(lr), "epoch": epoch, "val_loss": f"{curves[lr][epoch]:.6f}"}
        for lr in sorted(curves)
        for epoch in sorted(curves[lr])
    ]
    write_csv(path, rows, ["learning_rate", "epoch", "val_loss"])


def _write_curves_plot(path: Path, curves: Curves, chosen: float) -> None:
    """Validation loss per epoch, one line per LR; the best epoch of each is marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for lr in sorted(curves):
        losses = curves[lr]
        epochs = sorted(losses)
        label = f"LR {_lr_key(lr)}" + (" (chosen)" if lr == chosen else "")
        (line,) = ax.plot(epochs, [losses[epoch] for epoch in epochs], label=label, linewidth=2.2 if lr == chosen else 1.4)
        best = best_epoch(losses)
        ax.plot([best], [losses[best]], marker="o", color=line.get_color())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss")
    ax.set_title("LR sweep: new B, function-style, seed 1")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Choose the LR from finished sweep runs; write choice.json, table.csv, curves.csv and curves.png.

    table.csv and curves.png do not show diverged LRs. choice.json lists them, and curves.csv
    keeps their raw values.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path, help="finished sweep run directories")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lr_sweep"))
    args = parser.parse_args(argv)

    try:
        choice, curves, names = choose_lr(args.run_dirs)
    except SweepError as error:
        raise SystemExit(str(error)) from None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "choice.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    finite = _finite_curves(curves)
    _write_table(args.output_dir / "table.csv", finite, names, choice["learning_rate"])
    _write_curves_csv(args.output_dir / "curves.csv", curves)
    _write_curves_plot(args.output_dir / "curves.png", finite, choice["learning_rate"])
    print(f"[lr_sweep] chosen LR {_lr_key(choice['learning_rate'])} -> {args.output_dir}")
    return choice


if __name__ == "__main__":
    main()
