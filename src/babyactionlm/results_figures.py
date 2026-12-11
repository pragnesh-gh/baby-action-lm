"""Figures for the v2 results: validation-loss curves, per-tool bars, confusion matrices.

`make_results.build_results` calls `write_figures` with the loaded models in report order.
Each figure goes to PNG and PDF. `report_figures` also uses the shared style: `style`,
`save_figure`, `FAMILY_COLORS` and `TEXT_WIDTH` (the ACL full text width, in inches).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from babyactionlm.metrics_v2 import REAL_TOOLS

if TYPE_CHECKING:
    from babyactionlm.make_results import Model


TEXT_WIDTH = 6.75
FAMILY_COLORS = {
    "newA": "#2f6db3",
    "newB": "#1b9e77",
    "newC": "#e6ab02",
    "random": "#d95f02",
    "oldA512": "#999999",
    "oldB512": "#555555",
}


def _pyplot() -> Any:
    """Matplotlib with the file-only backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def style() -> Any:
    """Matplotlib with the report's small fonts and no top or right spine.

    The settings stay for every later figure in the same process.
    """
    plt = _pyplot()
    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.titlesize": 8,
            "axes.labelsize": 7.5,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def save_figure(fig: Any, out_dir: Path, name: str) -> None:
    """Save one figure as PNG and PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=160)
    fig.savefig(out_dir / f"{name}.pdf")
    _pyplot().close(fig)


VAL_LOSS_PANELS = [
    ("New tokenizer, JSON", ("newA", "newB", "newC", "random"), ("json_v2",)),
    ("New tokenizer, function-style", ("newA", "newB", "newC", "random"), ("func_v1",)),
    ("Old tokenizer @512", ("oldA512", "oldB512"), ("json_v2", "func_v1")),
]
BAR_FAMILIES = ("oldB512", "newA", "newB", "newC", "random", "functiongemma")
PER_TOOL_ORDER = ("create_calendar_event", "create_contact", "send_email", "show_map",
                  "open_wifi_settings", "turn_on_flashlight", "turn_off_flashlight")
CONFUSION_PANELS = [("newB", "func_v1"), ("random", "func_v1"), ("functiongemma", "native")]


def write_figures(models: Sequence[Model], out_dir: Path) -> None:
    """Write all result figures; ``models`` are in report order (family, then format)."""
    _val_loss_figure(models, out_dir)
    _per_tool_figure(models, out_dir)
    _confusion_figure(models, out_dir)


def _val_loss_figure(models: Sequence[Model], out_dir: Path) -> None:
    """Plot validation loss per epoch: a mean line and a min-max band over seeds.

    The old-tokenizer runs get their own panel, because losses of different tokenizers are not comparable.
    """
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(VAL_LOSS_PANELS), figsize=(13, 3.8))
    for ax, (title, families, formats) in zip(axes, VAL_LOSS_PANELS):
        drawn = False
        for model in models:
            if model.key[0] not in families or model.key[1] not in formats or not model.val_loss:
                continue
            curves = np.array([model.val_loss[seed] for seed in sorted(model.val_loss)])
            epochs = np.arange(1, curves.shape[1] + 1)
            label = model.label if len(formats) == 1 else f"{model.label} ({model.format_label})"
            (line,) = ax.plot(epochs, curves.mean(axis=0), label=label)
            ax.fill_between(epochs, curves.min(axis=0), curves.max(axis=0), color=line.get_color(), alpha=0.2)
            drawn = True
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        if drawn:
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "no runs", ha="center", va="center", transform=ax.transAxes)
    axes[0].set_ylabel("Validation loss (mean, min-max band)")
    save_figure(fig, out_dir, "val_loss")


def _per_tool_figure(models: Sequence[Model], out_dir: Path) -> None:
    """Per gold tool, best checkpoint, function-style (FunctionGemma: native), mean over seeds.

    Each model has a light bar (share of gold calls whose tool the model called) and a dark bar in
    front (share written exactly); the gap is right tool, wrong argument. Tools with arguments
    come first. Each tick label shows the gold call count, which is the same for all models.
    """
    group = [m for m in models if m.key[0] in BAR_FAMILIES and m.key[1] in ("func_v1", "native")]
    if not group:
        raise ValueError(f"per-tool figure: no function-style or FunctionGemma model of {BAR_FAMILIES} was loaded")
    plt = style()
    colors = {**FAMILY_COLORS, "functiongemma": "#7d7d7d"}
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.3))
    width = 0.84 / len(group)
    x = np.arange(len(PER_TOOL_ORDER))
    for i, model in enumerate(group):
        offset = x + (i - (len(group) - 1) / 2) * width
        tool = [np.mean(model.metric("best", "per_tool", t, "tool_recall", default=0.0)) for t in PER_TOOL_ORDER]
        exact = [np.mean(model.metric("best", "per_tool", t, "call_recall", default=0.0)) for t in PER_TOOL_ORDER]
        color = colors.get(model.key[0], "#333333")
        ax.bar(offset, tool, width * 0.92, color=color, alpha=0.28, lw=0)
        ax.bar(offset, exact, width * 0.92, color=color, label=model.label, lw=0)
    gold_counts = group[0].first_metrics()["per_tool"]
    labels = []
    for t in PER_TOOL_ORDER:
        name = t.replace("_", "\n", 1).replace("_", " ")
        labels.append(f"{name}\n({gold_counts.get(t, {}).get('n_gold_calls')} calls)")
    ax.set_xticks(x, labels, fontsize=6.5)
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("Share of gold calls")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    handles, names = ax.get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#555555", alpha=0.28, lw=0))
    names.append("light: right tool, any arguments")
    ax.legend(handles, names, ncol=len(names), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6.2,
              handlelength=1.2, columnspacing=1.0)
    save_figure(fig, out_dir, "per_tool")


def _confusion_figure(models: Sequence[Model], out_dir: Path) -> None:
    """Plot three confusion matrices: gold tool -> first predicted name, summed over seeds.

    They use the best checkpoint and single-call rows. The colour is row-normalised; the cells show the counts.
    """
    plt = _pyplot()
    tools = sorted(REAL_TOOLS)
    columns = [*tools, "<invented>", "<none>"]
    by_key = {model.key: model for model in models}
    panels = [by_key[key] for key in CONFUSION_PANELS if key in by_key]
    fig, axes = plt.subplots(1, max(len(panels), 1), figsize=(6 * max(len(panels), 1), 5.5), squeeze=False)
    for ax, model in zip(axes[0], panels):
        counts: Counter[tuple[str, str]] = Counter()
        for seed in model.seeds:
            for gold, predicted in model.ckpts[seed]["best"].metrics["confusion"].items():
                for name, n in predicted.items():
                    counts[(gold, name)] += n
        matrix = np.array([[counts[(gold, name)] for name in columns] for gold in tools], dtype=float)
        totals = matrix.sum(axis=1, keepdims=True)
        ax.imshow(np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0), cmap="Blues", vmin=0, vmax=1)
        for i in range(len(tools)):
            for j in range(len(columns)):
                if matrix[i, j]:
                    ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(columns)), [c.replace("_", " ") for c in columns], rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(tools)), [t.replace("_", " ") for t in tools], fontsize=7)
        seeds = f", {len(model.seeds)} seeds summed" if len(model.seeds) > 1 else ""
        ax.set_title(f"{model.label} ({model.format_label}{seeds})", fontsize=9)
        ax.set_xlabel("First predicted tool")
        ax.set_ylabel("Gold tool (single-call rows)")
    save_figure(fig, out_dir, "confusion")
