"""Tests for the report figures (ticket 17): grouping, effect orientation and the per-epoch readers."""

import csv
import json

import pytest

from babyactionlm import report_figures as rf


def _ladder_row(rung, model, fmt, exact, lenient="", ceiling=""):
    return {"rung": rung, "model": model, "format": fmt, "exact_call": str(exact), "exact_call_lenient": str(lenient), "ceiling_exact": str(ceiling)}


LADDER = [
    _ladder_row("old @128", "old A (v1)", "JSON (v1)", 0.0, 0.0, 0.15),
    _ladder_row("old @128", "old A (v1.5)", "key=value (v1.5)", 0.0, 0.0, 0.15),
    _ladder_row("old @512", "old A @512", "function", 0.15, 0.33, 0.15),
    _ladder_row("old @512", "old A @512", "JSON", 0.153, 0.33, 0.157),
    _ladder_row("new tokenizer", "new B", "function", 0.73, 0.74, 1.0),
    _ladder_row("new tokenizer", "new B", "JSON", 0.72, 0.725, 1.0),
    _ladder_row("no pretraining", "random-init", "function", 0.52, 0.53, 1.0),
    _ladder_row("zero-shot, 270M", "FunctionGemma 270M", "native", 0.61, 0.62),
    _ladder_row("floor", "majority", "", 0.0),
]


def test_ladder_bars_put_flat_and_json_formats_in_shared_slots_per_model():
    bars = rf.ladder_bars(LADDER)
    by_name = {b.model: b for b in bars}
    assert [b.model for b in bars] == ["old A @128", "old A @512", "new B", "random-init", "FunctionGemma 270M"]
    assert by_name["old A @128"].exact == {rf.JSON: 0.0, rf.FLAT: 0.0}
    assert by_name["old A @512"].lenient[rf.FLAT] == pytest.approx(0.33)
    assert by_name["FunctionGemma 270M"].exact == {"native": 0.61}
    assert by_name["new B"].stage == "Stage 3: new tokenizer"


def test_effects_flip_sign_and_ci_when_the_label_reads_the_other_way():
    main = [
        {"id": "json_vs_func_newB", "diff": "-0.0125", "ci_low": "-0.034", "ci_high": "0.0094"},
        {"id": "newB_vs_random_func_v1", "diff": "0.21", "ci_low": "0.035", "ci_high": "0.36"},
    ]
    extra = [{"id": "json_vs_func_random", "diff": "-0.206", "ci_low": "-0.375", "ci_high": "-0.051"}]
    effects = {e.label: e for e in rf.effects(main, extra)}
    flat_b = effects["new B: function − JSON"]
    assert (flat_b.diff, flat_b.ci_low, flat_b.ci_high) == pytest.approx((0.0125, -0.0094, 0.034))
    assert not flat_b.clear  # the interval includes 0
    flat_random = effects["random-init: function − JSON"]
    assert flat_random.diff == pytest.approx(0.206) and flat_random.clear
    assert effects["new B − random-init (function)"].clear


def test_effects_are_grouped_by_the_question_they_answer_in_report_order():
    rows = [
        {"id": i, "diff": "0.1", "ci_low": "0.05", "ci_high": "0.15"}
        for i in ("toollist_vs_newB_func_v1", "json_vs_func_newB", "newB_vs_random_func_v1", "oldB512_vs_newB_func_v1")
    ]
    groups = [e.group for e in rf.effects(rows)]
    assert groups == ["RQ2: context window and tokenizer", "RQ3: pretraining", "RQ4: JSON target format", "Other factors"]


def test_effect_numbers_print_like_the_report():
    assert rf.format_diff(rf.Effect("g", "x", 0.2092, 0.0350, 0.3646, True)) == "+0.21"
    assert rf.format_diff(rf.Effect("g", "x", -0.5834, -0.6164, -0.5512, True)) == "−0.58"
    # a tiny difference keeps enough digits to show it is not zero
    assert rf.format_diff(rf.Effect("g", "x", -0.0062, -0.0125, -0.0003, True)) == "−0.006"


def test_effects_follow_the_tables_clear_flag_when_present():
    # A one-seed pair: the interval excludes 0, but make_results marks it not clear.
    extra = [{"id": "toollist_vs_newB_func_v1", "diff": "0.038", "ci_low": "0.018", "ci_high": "0.058", "clear": "False"}]
    (tool_list,) = rf.effects(extra)
    assert tool_list.ci_low > 0 and not tool_list.clear


def test_epoch_readers_return_sorted_epochs(tmp_path):
    for epoch, exact in [(10, 0.6), (2, 0.2)]:
        path = tmp_path / "eval" / "newB-func_v1-s1" / f"epoch_{epoch:02d}" / "eval"
        path.mkdir(parents=True)
        (path / "metrics.json").write_text(json.dumps({"summary": {"exact_call": exact}}), encoding="utf-8")
    run = tmp_path / "runs" / "newB-func_v1-s1"
    run.mkdir(parents=True)
    (run / "selection.json").write_text(json.dumps({"val_loss_by_epoch": {"epoch_02": 0.5, "epoch_01": 1.0}}), encoding="utf-8")
    assert rf.epoch_scores(tmp_path / "eval", "newB-func_v1-s1") == [(2, 0.2), (10, 0.6)]
    assert rf.epoch_losses(tmp_path / "runs", "newB-func_v1-s1") == [(1, 1.0), (2, 0.5)]


def test_write_report_figures_writes_pdf_and_png(tmp_path):
    tables = tmp_path / "results" / "tables"
    tables.mkdir(parents=True)
    with (tables / "ladder.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(LADDER[0]))
        writer.writeheader()
        writer.writerows(LADDER)
    header = "id,diff,ci_low,ci_high,clear\n"
    (tables / "tests_main.csv").write_text(header + "newB_vs_random_func_v1,0.2,0.1,0.3,True\n", encoding="utf-8")
    (tables / "tests_extra.csv").write_text(header + "lowdata_newB_vs_random,-0.01,-0.02,0.0,False\n", encoding="utf-8")
    sweep = tmp_path / "sweep"
    sweep.mkdir()
    (sweep / "curves.csv").write_text("learning_rate,epoch,val_loss\n0.001,1,1.0\n0.001,2,0.5\n0.0001,1,2.0\n0.0001,2,1.5\n", encoding="utf-8")
    (sweep / "choice.json").write_text(json.dumps({"learning_rate": 0.001}), encoding="utf-8")
    rf.write_report_figures(tmp_path / "results", tmp_path / "eval", tmp_path / "runs", sweep)
    for name in ("ladder", "epochs", "effects", "lr_sweep"):
        for ext in ("pdf", "png"):
            assert (tmp_path / "results" / "figures" / f"{name}.{ext}").is_file()
