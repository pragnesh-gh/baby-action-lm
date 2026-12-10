"""Report figures (ticket 17, G17-9): the stage ladder, per-epoch curves, effect sizes and the LR sweep.

They read the tables that `make_results` writes (`results/v2/tables/*.csv`), the per-epoch evals in
`outputs/eval/<run>/epoch_*/eval/metrics.json`, each run's `selection.json` and the LR sweep curves,
so they rebuild in seconds without rerunning the bootstrap:

    python -m babyactionlm.report_figures

`make_results.build_results` also calls `write_report_figures` after it writes the tables.
Each figure is sized for the ACL two-column page and saved as PDF and PNG.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from babyactionlm.results_figures import FAMILY_COLORS, TEXT_WIDTH, save_figure as _save, style as _style

COLUMN_WIDTH = 3.25  # inches, ACL single column

FLAT = "flat"
JSON = "JSON"
COLORS = {FLAT: "#2f6db3", JSON: "#e08a2c", "native": "#7d7d7d"}
LENIENT_COLOR = "#7b2a8e"  # purple: apart from the blue/orange bars and the red ceiling
FAMILY_NAMES = {
    "newA": "new A",
    "newB": "new B",
    "newC": "new C",
    "random": "random-init",
    "oldA512": "old A @512",
    "oldB512": "old B @512",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _num(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None


# --- Ladder ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LadderBar:
    """One model row of the ladder: strict and lenient exact call per format."""

    stage: str
    model: str
    exact: Mapping[str, float]
    lenient: Mapping[str, float]


def ladder_bars(ladder_rows: Sequence[Mapping[str, str]]) -> list[LadderBar]:
    """Group `ladder.csv` rows into one bar group per model, in stage order.

    Flat formats (v1.5 key=value, v2 function-style) share one slot and JSON (v1 or v2) the other,
    so every stage answers the same "nested vs flat" question. FunctionGemma keeps its native format.
    """
    stages = {
        "old @128": "Stage 1: 128 tokens",
        "old @512": "Stage 2: 512 tokens",
        "new tokenizer": "Stage 3: new tokenizer",
        "new tokenizer, mixed data": "Stage 3: new tokenizer",
        "no pretraining": "Stage 3: new tokenizer",
        "zero-shot, 270M": "Reference",
    }
    groups: dict[str, dict[str, Any]] = {}
    for row in ladder_rows:
        if row["rung"] not in stages:
            continue
        model = row["model"]
        name = model.split(" (")[0] if row["rung"] == "old @128" else model
        if row["rung"] == "old @128":
            name = f"{name} @128"
        fmt = row["format"].lower()
        slot = JSON if "json" in fmt else ("native" if fmt == "native" else FLAT)
        group = groups.setdefault(name, {"stage": stages[row["rung"]], "exact": {}, "lenient": {}})
        group["exact"][slot] = float(row["exact_call"])
        if row.get("exact_call_lenient"):
            group["lenient"][slot] = float(row["exact_call_lenient"])
    return [LadderBar(g["stage"], name, g["exact"], g["lenient"]) for name, g in groups.items()]


def ladder_figure(ladder_csv: Path, out_dir: Path) -> None:
    """Figure 2: exact call by stage (bars) with lenient exact call (diamonds) and the old-tokenizer ceiling."""
    rows = _read_csv(ladder_csv)
    bars = ladder_bars(rows)
    # The function-style ceiling of the coursework tokenizer at 512 tokens (0.151); the JSON
    # ceiling (0.157) is in Table 1. Not a minimum over all old rows: Stage 1 key=value is 0.150.
    old_ceiling = next(
        (_num(r["ceiling_exact"]) for r in rows if r["rung"] == "old @512" and r["format"] == "function"), None
    )
    plt = _style()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.9))
    height = 0.36
    labels, y = [], 0.0
    positions: list[float] = []
    previous_stage = None
    for bar in bars:
        if previous_stage is not None and bar.stage != previous_stage:
            y += 0.5
        previous_stage = bar.stage
        positions.append(y)
        labels.append(bar.model)
        slots = [s for s in (FLAT, JSON, "native") if s in bar.exact]
        for i, slot in enumerate(slots):
            offset = (i - (len(slots) - 1) / 2) * height
            value = bar.exact[slot]
            ax.barh(y + offset, value, height * 0.95, color=COLORS[slot])
            # White box: the value stays readable where the dashed ceiling line passes behind it.
            ax.text(value + 0.008, y + offset, f"{value:.2f}", va="center", fontsize=5.3, zorder=5,
                    bbox={"boxstyle": "square,pad=0.05", "fc": "white", "ec": "none"})
            if slot in bar.lenient and bar.lenient[slot] - value > 0.02:
                lenient = bar.lenient[slot]
                # A dotted line from the bar's value text to a purple diamond: easy to see, and
                # clearly tied to its bar. The value is in brackets so it is not read as the bar's.
                ax.plot([value + 0.045, lenient], [y + offset] * 2, color=LENIENT_COLOR, ls=":", lw=0.8)
                ax.plot([lenient], [y + offset], marker="D", ms=3.6, color=LENIENT_COLOR, mec="white", mew=0.4)
                ax.text(lenient + 0.012, y + offset, f"({lenient:.2f})", va="center", fontsize=5.3, color=LENIENT_COLOR)
        y += 1.0
    if old_ceiling:
        top = positions[[b.stage for b in bars].index("Stage 3: new tokenizer")] - 0.75
        ax.plot([old_ceiling, old_ceiling], [-0.6, top], color="#c0392b", ls="--", lw=1)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Exact call (eval, 961 rows)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS[FLAT], label="function-style / key=value"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS[JSON], label="JSON"),
        plt.Line2D([], [], color=LENIENT_COLOR, ls=":", lw=0.8, marker="D", ms=3.6, mec="white", mew=0.4, label="lenient exact call"),
        plt.Line2D([], [], color="#c0392b", ls="--", lw=1, label="tokenizer ceiling"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.3, 1.0), ncol=2, frameon=False, columnspacing=0.8, handlelength=1.4)
    ax.grid(axis="x", alpha=0.3)
    _save(fig, out_dir, "ladder")


# --- Per-epoch curves --------------------------------------------------------------------------


def epoch_scores(eval_root: Path, run: str) -> list[tuple[int, float]]:
    """(epoch, exact call) for every scored `epoch_NN` checkpoint of one run, in epoch order."""
    points = []
    for metrics in sorted(Path(eval_root, run).glob("epoch_*/eval/metrics.json")):
        epoch = int(metrics.parent.parent.name.split("_")[1])
        points.append((epoch, float(json.loads(metrics.read_text(encoding="utf-8"))["summary"]["exact_call"])))
    return sorted(points)


def epoch_losses(runs_root: Path, run: str) -> list[tuple[int, float]]:
    """(epoch, validation loss) from a run's selection.json."""
    selection = json.loads(Path(runs_root, run, "selection.json").read_text(encoding="utf-8"))
    losses = selection["val_loss_by_epoch"]
    return sorted((int(epoch.split("_")[1]), float(loss)) for epoch, loss in losses.items())


EPOCH_FAMILIES = ("newA", "newB", "newC", "random", "oldA512", "oldB512")


def epoch_figure(
    eval_root: Path,
    runs_root: Path,
    out_dir: Path,
    functiongemma_exact: float | None = None,
    fmt: str = "func_v1",
    seed: int = 1,
) -> None:
    """Figure 3: exact call per fine-tuning epoch (left) and validation loss per epoch (right).

    One seed and one format, because only seed 1 of the function-style runs has per-epoch evals.
    """
    plt = _style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.25))
    for family in EPOCH_FAMILIES:
        run = f"{family}-{fmt}-s{seed}"
        style = {"color": FAMILY_COLORS[family], "label": FAMILY_NAMES[family], "lw": 1.4}
        if family.startswith("old"):
            style["ls"] = "--"
        elif family == "random":
            style["ls"] = (0, (1.2, 1.2))  # dotted: apart from new C's similar color, also in gray print
        scores = epoch_scores(eval_root, run)
        if scores:
            left.plot(*zip(*scores), marker="o", ms=2.5, **style)
        if Path(runs_root, run, "selection.json").is_file():
            right.plot(*zip(*epoch_losses(runs_root, run)), **style)
    if functiongemma_exact is not None:
        left.axhline(functiongemma_exact, color=COLORS["native"], lw=1, ls=":")
        left.text(25, functiongemma_exact - 0.05, "FunctionGemma (zero-shot)", ha="right", fontsize=6, color="#555555")
    left.set_xlabel("Fine-tuning epoch")
    left.set_ylabel("Exact call (eval)")
    left.set_ylim(0, 0.8)
    left.set_title("(a) Exact call per epoch")
    right.set_xlabel("Fine-tuning epoch")
    right.set_ylabel("Validation loss (log)")
    right.set_yscale("log")
    right.set_title("(b) Validation loss per epoch")
    right.text(
        0.98, 0.97, "old models use another tokenizer:\ntheir loss is not comparable",
        transform=right.transAxes, ha="right", va="top", fontsize=5.8, color="#555555",
    )
    for ax in (left, right):
        ax.grid(alpha=0.3)
        ax.set_xlim(0.5, 25.5)
    left.legend(loc="lower right", bbox_to_anchor=(1.0, 0.17), frameon=False, ncol=2)
    _save(fig, out_dir, "epochs")


# --- Effect sizes ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Effect:
    """One difference in exact call (first minus second) with its 95% CI, oriented as `label` says."""

    group: str  # the research question it answers, as in the Results headings
    label: str
    diff: float
    ci_low: float
    ci_high: float
    clear: bool  # the 95% CI excludes 0, and not one seed on each side


MINUS = "\u2212"
RQ2 = "RQ2: context window and tokenizer"
RQ3 = "RQ3: pretraining"
RQ4 = "RQ4: JSON target format"
OTHER = "Other factors"

# (test id, group, label as "first − second", flip sign?) in report order
EFFECTS: Sequence[tuple[str, str, str, bool]] = (
    ("oldB512_vs_newB_func_v1", RQ2, f"new B {MINUS} old B @512 (function)", True),
    ("newB_vs_random_func_v1", RQ3, f"new B {MINUS} random-init (function)", False),
    ("newB_vs_random_json_v2", RQ3, f"new B {MINUS} random-init (JSON)", False),
    ("lowdata_newB_vs_random", RQ3, f"new B {MINUS} random-init, 1,000 rows", False),
    ("json_vs_func_newB", RQ4, f"new B: function {MINUS} JSON", True),
    ("json_vs_func_newC", RQ4, f"new C: function {MINUS} JSON", True),
    ("json_vs_func_random", RQ4, f"random-init: function {MINUS} JSON", True),
    ("newA_vs_newB_func_v1", OTHER, f"more text: new B {MINUS} new A", True),
    ("newB_vs_newC_func_v1", OTHER, f"modern prose: new C {MINUS} new B", True),
    ("newB_vs_newC_json_v2", OTHER, f"modern prose: new C {MINUS} new B (JSON)", True),
    ("toollist_vs_newB_func_v1", OTHER, f"tool list: with {MINUS} without (1 seed)", False),
)


def effects(*tables: Sequence[Mapping[str, str]]) -> list[Effect]:
    """Pick the report's effects from the test tables and orient each one as its label reads."""
    rows = {r["id"]: r for table in tables for r in table}
    out = []
    for test_id, group, label, flip in EFFECTS:
        if test_id not in rows:
            continue
        r = rows[test_id]
        diff, low, high = float(r["diff"]), float(r["ci_low"]), float(r["ci_high"])
        if flip:
            diff, low, high = -diff, -high, -low
        # The table's `clear` flag (make_results.is_clear): a one-seed pair is never clear.
        clear = r["clear"] == "True" if "clear" in r else (low > 0 or high < 0)
        out.append(Effect(group, label, diff, low, high, clear))
    return out


def _num_text(value: float, sign: bool = False, min_digits: int = 2) -> str:
    """At least `min_digits` decimals, more if a tiny value needs them to show it is not zero; a real minus sign."""
    size = abs(value)
    digits = max(min_digits, 2 if size >= 0.01 or size == 0 else 3 if size >= 0.001 else 4)
    text = f"{size:.{digits}f}"
    if value < 0:
        return MINUS + text
    return ("+" if sign and value > 0 else "") + text


def format_diff(e: Effect) -> str:
    """'+0.21': the measured difference with a sign, as the report text writes it."""
    # below 0.01 one more decimal, so a small difference does not print as zero
    return _num_text(e.diff, True, 3 if abs(e.diff) < 0.01 else 2)


def effects_figure(main_csv: Path, extra_csv: Path, out_dir: Path) -> None:
    """Figure 5: differences in exact call with 95% intervals (resampling), grouped by research question.

    One column wide, so it can float next to the Results text (the pages there already carry two
    full-width figures). Each row says which setup is subtracted from which, the dot is the measured
    difference with its value printed beside the line, and the line is the 95% interval.
    """
    from matplotlib.transforms import blended_transform_factory

    items = effects(_read_csv(main_csv), _read_csv(extra_csv))
    plt = _style()
    ys: list[float] = []
    headers: list[tuple[float, str]] = []
    y = 0.0
    for e in items:
        if not headers or headers[-1][1] != e.group:
            headers.append((y, e.group))
            y += 1.0
        ys.append(y)
        y += 1.0
    # Fixed margins (inches): tight_layout would squeeze the axes to fit the header text.
    left, right, top, bottom, row = 1.6, 0.06, 0.52, 0.36, 0.165
    height = top + bottom + row * y
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, height))
    fig.subplots_adjust(left=left / COLUMN_WIDTH, right=1 - right / COLUMN_WIDTH, top=1 - top / height, bottom=bottom / height)
    clear_color, unclear_color = "#2f6db3", "#9a9a9a"
    for e, yi in zip(items, ys):
        color = clear_color if e.clear else unclear_color
        ax.plot([e.ci_low, e.ci_high], [yi, yi], color=color, lw=1.8, zorder=3, solid_capstyle="butt")
        ax.plot(e.diff, yi, "o", ms=4.0, color=color, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        ax.text(max(e.ci_high, e.diff) + 0.015, yi, format_diff(e), va="center", ha="left", fontsize=5.8, color=color)
    heads = blended_transform_factory(fig.transFigure, ax.transData)
    for yh, title in headers:
        # on a white box: a long heading runs into the plot, where its row has no data
        ax.text(0.01, yh, title, transform=heads, va="center", ha="left", fontsize=6.4, fontweight="bold", zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
        if yh > 0:
            ax.axhline(yh - 0.5, color="#dddddd", lw=0.5, zorder=0)
    # Dashed and behind the markers, so it does not hide short intervals near zero.
    ax.axvline(0, color="#333333", lw=0.7, ls="--", zorder=1.5)
    at_zero = blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(0, 1.01, "← second higher ", transform=at_zero, ha="right", va="bottom", fontsize=5.6, color="#444444")
    ax.text(0, 1.01, " first higher →", transform=at_zero, ha="left", va="bottom", fontsize=5.6, color="#444444")
    ax.set_yticks(ys, [e.label for e in items], fontsize=5.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.4, -0.6)
    ax.set_xlim(-0.2, 0.8)
    ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    # centred on the figure, not the axes, so it is not cut at the right edge
    fig.text(0.5, 0.008, "difference in exact call (first minus second)", ha="center", va="bottom", fontsize=6.4)
    ax.tick_params(axis="x", labelsize=6.0)
    ax.grid(axis="x", alpha=0.3)
    handles = [
        plt.Line2D([], [], color="#444444", marker="o", lw=0, ms=4.0, label="dot: measured difference"),
        plt.Line2D([], [], color="#444444", lw=1.8, label="line: 95% interval"),
        plt.Line2D([], [], color=clear_color, lw=4, label="blue: clear (line misses 0)"),
        plt.Line2D([], [], color=unclear_color, lw=4, label="gray: not clear (or 1 seed)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=5.8,
               handlelength=1.4, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "effects.png", dpi=200)
    fig.savefig(out_dir / "effects.pdf")
    plt.close(fig)


# --- LR sweep ----------------------------------------------------------------------------------


def lr_sweep_figure(curves_csv: Path, choice_json: Path, out_dir: Path) -> None:
    """Figure 5: validation loss per epoch for each fine-tuning learning rate (new B, function-style, seed 1)."""
    rows = _read_csv(curves_csv)
    chosen = float(json.loads(Path(choice_json).read_text(encoding="utf-8"))["learning_rate"])
    curves: dict[float, list[tuple[int, float]]] = {}
    for r in rows:
        curves.setdefault(float(r["learning_rate"]), []).append((int(r["epoch"]), float(r["val_loss"])))
    plt = _style()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.9))
    cmap = plt.get_cmap("viridis")
    for i, lr in enumerate(sorted(curves)):
        points = sorted(curves[lr])
        label = f"{lr:g}" + (" (chosen)" if lr == chosen else "")
        ax.plot(*zip(*points), color=cmap(i / max(len(curves) - 1, 1)), lw=2.2 if lr == chosen else 1.1, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Fine-tuning epoch")
    ax.set_ylabel("Validation loss (log)")
    ax.grid(alpha=0.3)
    ax.legend(title="learning rate", loc="upper right", frameon=False, ncol=2, title_fontsize=6.5)
    _save(fig, out_dir, "lr_sweep")


# --- Entry points ------------------------------------------------------------------------------


def _functiongemma_exact(ladder_csv: Path) -> float | None:
    for row in _read_csv(ladder_csv):
        if row["model"].startswith("FunctionGemma"):
            return float(row["exact_call"])
    return None


def write_report_figures(
    results_dir: Path,
    eval_root: Path,
    runs_root: Path,
    lr_sweep_dir: Path | None = None,
) -> None:
    """Write every report figure into `results_dir/figures` from the tables in `results_dir/tables`."""
    tables, figures = Path(results_dir) / "tables", Path(results_dir) / "figures"
    ladder_figure(tables / "ladder.csv", figures)
    epoch_figure(eval_root, runs_root, figures, _functiongemma_exact(tables / "ladder.csv"))
    effects_figure(tables / "tests_main.csv", tables / "tests_extra.csv", figures)
    if lr_sweep_dir is not None and (Path(lr_sweep_dir) / "curves.csv").is_file():
        lr_sweep_figure(Path(lr_sweep_dir) / "curves.csv", Path(lr_sweep_dir) / "choice.json", figures)


def main(argv: list[str] | None = None) -> None:
    """CLI: `python -m babyactionlm.report_figures` with the repo's default paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/v2"))
    parser.add_argument("--eval-root", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--lr-sweep", type=Path, default=Path("results/lr_sweep"))
    args = parser.parse_args(argv)
    write_report_figures(args.results, args.eval_root, args.runs_root, args.lr_sweep)
    print(f"wrote {args.results / 'figures'}")


if __name__ == "__main__":
    main()
