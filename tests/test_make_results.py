"""Ticket 16 tests through make_results' interface: `build_results` on tiny synthetic eval trees."""

import csv
import json
import re

import pytest

from babyactionlm import evaluate_v2, functiongemma
from babyactionlm.make_results import build_results, is_clear
from babyactionlm.schema import ToolCall
from babyactionlm.target_formats import target_format

MAP = ToolCall("show_map", {"query": "Cafe"})
EMAIL = ToolCall("send_email", {"to": "a@b.c", "subject": "Hi"})
LIGHT = ToolCall("turn_on_flashlight", {})
PARK = ToolCall("show_map", {"query": "Park"})
WRONG_MAP = ToolCall("show_map", {"query": "Bar"})

# (id, gold calls, relative_only_date)
ROWS = [("r1", [MAP], False), ("r2", [EMAIL], False), ("r3", [LIGHT], False), ("r4", [LIGHT, PARK], True)]

# Per run: the predicted calls for each row. Exact-call counts are given in the comments.
PREDICTIONS = {
    "newB-func_v1-s1": [[MAP], [EMAIL], [LIGHT], [LIGHT]],  # 3/4
    "newB-func_v1-s2": [[MAP], [EMAIL], [MAP], [LIGHT]],  # 2/4
    "newB-json_v2-s1": [[MAP], [EMAIL], [LIGHT], [LIGHT, PARK]],  # 4/4
    "newB-json_v2-s2": [[MAP], [EMAIL], [LIGHT], [LIGHT]],  # 3/4
    "random-func_v1-s1": [[WRONG_MAP], [EMAIL], [MAP], []],  # 1/4
    "random-func_v1-s2": [[MAP], [MAP], [MAP], []],  # 1/4
    "random-json_v2-s1": [[WRONG_MAP], [MAP], [LIGHT], []],  # 1/4
    "random-json_v2-s2": [[WRONG_MAP], [MAP], [MAP], []],  # 0/4
    # Tool-list ablation: one seed, and row r4 is excluded (over 512 tokens with the tool list).
    "newB-tools-func_v1-s1": [[MAP], [MAP], [LIGHT], None],  # 2/3
    # Low-data comparison: three-part family names, seed 3 only.
    "lowdata-newB-func_v1-s3": [[MAP], [EMAIL], [LIGHT], []],  # 3/4
    "lowdata-random-func_v1-s3": [[MAP], [EMAIL], [MAP], []],  # 2/4
}
# Eval directories that are not grid runs: they must be ignored even though they hold evals.
NOT_GRID_RUNS = ("functiongemma-270m", "sweep-newB-func_v1-s1-lr0.001", "smoke-oldA-json_v2")

# A second tree for the qualitative buckets: raw headline outputs, one row per outcome.
OUTCOME_ROWS = [(f"q{i}", [MAP], False) for i in range(1, 10)]
OUTCOME_RAWS = [
    'show_map(query="Cafe")', 'show_map(query="Cafe")', 'show_map(query="Cafe")', 'show_map(query="Cafe")',  # exact
    'show_map(query="Bar")',  # wrong_args
    'send_email(to="a")',  # wrong_tool
    "show_mapp()",  # wrong_tool: invented name
    'show_map(query="Ca',  # unparsed: cut off
    "",  # unparsed: no output
]

# Ticket 03 rows (only the columns make_results reads) and a ticket 09 tokenizer report.
REMEASURE = [
    {"model": "v15-babyB-dsl-3", "eval_set": "eval", "table": "main", "v2_exact_call": "0.1"},
    {"model": "v1-babyA-json", "eval_set": "validation", "table": "main", "v2_exact_call": "0.9"},
    {"model": "functiongemma-zero-shot (reference; official rerun in ticket 15)", "eval_set": "eval",
     "table": "reference", "v2_exact_call": "0.2"},
    {"model": "uniform-random-tool", "eval_set": "eval", "table": "reference", "v2_exact_call": "0.0"},
]
REMEASURE_COLUMNS = ["model", "eval_set", "table", "v1_function_accuracy", "v1_tool_call_exact_match", "v2_tool_accuracy",
                     "v2_exact_call", "v2_exact_call_lenient", "ceiling_v2_exact"]


def _tokenizer(vocab, passed, ceiling):
    return {
        "vocab_size": vocab,
        "gate": {"passed": passed, "argument_value_round_trip": 1.0},
        "tokens_per_char": {"command": 0.25, "json_v2": 0.27, "func_v1": 0.3},
        "exact_match_ceiling": {"eval/json_v2": ceiling, "eval/func_v1": ceiling},
    }


# "old~50%" checks the LaTeX escapes of ~ and %.
TOKENIZER_REPORT = {
    "chosen": "byte_bpe",
    "tokenizers": {
        "byte_bpe": _tokenizer(8000, True, 1.0),
        "old": _tokenizer(16000, False, 0.15),
        "old~50%": _tokenizer(32000, False, 0.5),
    },
}


def _gold(calls):
    return [{"name": c.name, "arguments": c.arguments} for c in calls]


def _record(row_id, gold, relative, raw):
    return {
        "id": row_id,
        "prompt": f"Date: 2024-09-15 (Sunday) 17:35\nCommand: command {row_id}\nOutput:\n",
        "raw_output": raw,
        "gold": _gold(gold),
        "tags": {"n_calls": len(gold), "relative_only_date": relative},
        "no_eos": False,
        "n_generated_tokens": 10,
    }


def _write_run(eval_root, runs_root, name, rows, raws, reverse=False):
    """One run's best and last evals (raw None: row not evaluated); runs_root=None writes no selection.json."""
    fmt = "func_v1" if "func_v1" in name else "json_v2"
    records = [_record(rid, gold, rel, raw) for (rid, gold, rel), raw in zip(rows, raws) if raw is not None]
    metrics = evaluate_v2.score_predictions(records, fmt)
    lines = [json.dumps(r) + "\n" for r in records]
    for ckpt in ("best", "last"):
        out = eval_root / name / ckpt / "eval"
        out.mkdir(parents=True)
        (out / "predictions.jsonl").write_text("".join(reversed(lines) if reverse else lines), encoding="utf-8")
        payload = {"run": name, "ckpt": ckpt, "target_format": fmt, **metrics}
        (out / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    if runs_root is not None:
        run_dir = runs_root / name
        run_dir.mkdir(parents=True)
        losses = {f"epoch_{e:02d}": 1.0 / e for e in range(1, 4)}
        (run_dir / "selection.json").write_text(json.dumps({"best": "epoch_03", "last": "epoch_03", "val_loss_by_epoch": losses}))


def _write_functiongemma(fg_dir):
    raws = [
        "<start_function_call>call:show_map{query:<escape>Cafe<escape>}<end_function_call>",
        "<start_function_call>call:create_contact{}<end_function_call>",
        "<start_function_call>call:turn_on_flashlight{}<end_function_call>",
        "<start_function_call>call:turn_on_flashlight{}<end_function_call>",
    ]
    records = [_record(rid, gold, rel, raw) for (rid, gold, rel), raw in zip(ROWS, raws)]
    fg_dir.mkdir(parents=True)
    (fg_dir / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    metrics = evaluate_v2.score_predictions(records, functiongemma.NATIVE_OUTPUT)
    (fg_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def _read(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _tests(out):
    return {r["id"]: r for table in ("tests_main", "tests_extra") for r in _read(out / "tables" / f"{table}.csv")}


def _render(name, calls):
    return target_format("func_v1" if "func_v1" in name else "json_v2").render(calls)


@pytest.fixture
def built(tmp_path):
    eval_root, runs_root = tmp_path / "eval", tmp_path / "runs"
    for name, preds in PREDICTIONS.items():
        _write_run(eval_root, runs_root, name, ROWS, [None if p is None else _render(name, p) for p in preds])
    for name in NOT_GRID_RUNS:
        _write_run(eval_root, None, name, ROWS, [_render("func_v1", [MAP])] * len(ROWS))
    _write_functiongemma(tmp_path / "fg")
    remeasure = tmp_path / "remeasure.csv"
    with remeasure.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REMEASURE_COLUMNS)
        writer.writeheader()
        writer.writerows(REMEASURE)
    tokenizer_report = tmp_path / "report.json"
    tokenizer_report.write_text(json.dumps(TOKENIZER_REPORT), encoding="utf-8")
    out = tmp_path / "v2"
    build_results(eval_root, runs_root, out, functiongemma_dir=tmp_path / "fg", remeasure_csv=remeasure,
                  tokenizer_report=tokenizer_report, n_resamples=200)
    return out


def _build_outcomes(root, reverse):
    """Headline run with one row per outcome, a perfect one-seed tool-list run, a two-seed all-wrong random-init."""
    eval_root, runs_root = root / "eval", root / "runs"
    _write_run(eval_root, runs_root, "newB-func_v1-s1", OUTCOME_ROWS, OUTCOME_RAWS, reverse)
    _write_run(eval_root, runs_root, "newB-tools-func_v1-s1", OUTCOME_ROWS, ['show_map(query="Cafe")'] * 9, reverse)
    for seed in (1, 2):
        _write_run(eval_root, runs_root, f"random-func_v1-s{seed}", OUTCOME_ROWS, [""] * 9, reverse)
    build_results(eval_root, runs_root, root / "v2", n_resamples=2000)
    return root / "v2"


@pytest.fixture
def outcomes(tmp_path):
    return _build_outcomes(tmp_path / "outcomes", reverse=False)


def test_build_results_writes_every_table_figure_and_the_examples(built):
    for table in ("main", "per_tool", "subsets", "ladder", "tokenizer", "remeasure", "tests_main", "tests_extra"):
        assert (built / "tables" / f"{table}.csv").is_file(), table
        assert (built / "tables" / f"{table}.tex").is_file(), table
    for figure in ("val_loss", "per_tool", "confusion"):
        assert (built / "figures" / f"{figure}.png").is_file(), figure
        assert (built / "figures" / f"{figure}.pdf").is_file(), figure
    assert (built / "qualitative.md").is_file()


def test_grid_run_names_give_family_format_and_seed_and_other_directories_are_ignored(built):
    rows = _read(built / "tables" / "main.csv")
    # Families may contain dashes (newB-tools); the sweep, smoke and functiongemma eval dirs are not grid runs.
    assert {(r["family"], r["format"]) for r in rows} == {
        ("newB", "json_v2"), ("newB", "func_v1"), ("random", "json_v2"), ("random", "func_v1"),
        ("newB-tools", "func_v1"), ("lowdata-newB", "func_v1"), ("lowdata-random", "func_v1"), ("functiongemma", "native"),
    }
    n_seeds = {r["family"]: r["n_seeds"] for r in rows}
    assert n_seeds["newB-tools"] == n_seeds["lowdata-random"] == "1"
    # Both low-data runs are seed 3, so their comparison has one McNemar pair: seed 3.
    lowdata = _tests(built)["lowdata_newB_vs_random"]
    assert (lowdata["seeds_a"], lowdata["seeds_b"], lowdata["mcnemar_seeds_p05"]) == ("1", "1", "0/1")
    assert (lowdata["mcnemar_p_s1"], lowdata["mcnemar_p_s2"]) == ("", "") and lowdata["mcnemar_p_s3"] != ""


def test_main_table_gives_mean_sample_std_and_spread_over_seeds(built):
    rows = {(r["family"], r["format"], r["ckpt"]): r for r in _read(built / "tables" / "main.csv")}
    new_b_func = rows[("newB", "func_v1", "best")]
    assert new_b_func["n_seeds"] == "2"
    assert float(new_b_func["exact_call_mean"]) == pytest.approx(0.625)
    assert float(new_b_func["exact_call_std"]) == pytest.approx(0.176777, abs=1e-6)  # sample std of 0.75, 0.5
    assert float(new_b_func["exact_call_min"]) == pytest.approx(0.5)
    assert float(new_b_func["exact_call_max"]) == pytest.approx(0.75)
    assert float(rows[("random", "json_v2", "best")]["exact_call_mean"]) == pytest.approx(0.125)
    assert float(rows[("functiongemma", "native", "zero_shot")]["exact_call_mean"]) == pytest.approx(0.5)
    one_seed = rows[("newB-tools", "func_v1", "best")]
    # One seed: mean, min and max are its value, and there is no std.
    assert [one_seed[f"exact_call_{stat}"] for stat in ("mean", "std", "min", "max")] == [
        "0.6666666666666666", "", "0.6666666666666666", "0.6666666666666666",
    ]


def test_latex_tables_format_cells_and_escape_text_and_the_note(built):
    main = (built / "tables" / "main.tex").read_text(encoding="utf-8").splitlines()
    assert main[:4] == [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Model & Format & Seeds & Tool acc. & Exact call (best) & Exact call (last) & Lenient exact & Call F1 \\",
        r"\midrule",
    ]
    assert main[-2:] == [r"\bottomrule", r"\end{tabular}"]
    new_b_func = next(line for line in main if line.startswith("new B & function"))
    assert new_b_func.split(" & ")[2:5:2] == ["2", r"0.625 $\pm$ 0.177"]  # seeds; mean ± std over seeds
    tools = next(line for line in main if line.startswith("new B + tool list"))
    assert tools.split(" & ")[4] == "0.667"  # one seed: just the mean
    ladder = (built / "tables" / "ladder.tex").read_text(encoding="utf-8").splitlines()
    assert next(line for line in ladder if line.startswith("zero-shot")).endswith(r"& -- \\")  # None
    # Text escaped (_, ~ and %), booleans as yes/no, integers as they are, floats to 3 digits.
    assert (built / "tables" / "tokenizer.tex").read_text(encoding="utf-8").splitlines() == [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Tokenizer & Vocab & Gate & Value round trip & Tok/char command & Tok/char function & Ceiling JSON & Ceiling function \\",
        r"\midrule",
        r"byte\_bpe & 8000 & yes & 1.000 & 0.250 & 0.300 & 1.000 & 1.000 \\",
        r"old & 16000 & no & 1.000 & 0.250 & 0.300 & 0.150 & 0.150 \\",
        r"old\textasciitilde{}50\% & 32000 & no & 1.000 & 0.250 & 0.300 & 0.500 & 0.500 \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    note = (built / "tables" / "tests_main.tex").read_text(encoding="utf-8").splitlines()[-1]
    assert note == (
        r"\par\smallskip{\footnotesize Main comparisons on strict exact call, best checkpoint. Diff = mean(A) - mean(B) "
        r"with a 95\% two-level bootstrap CI (eval rows and seeds resampled). A difference is clear when its CI "
        r"excludes 0. McNemar: seed-matched pairs with p < .05.}"
    )


def test_ladder_starts_with_the_old_models_at_128_and_ends_with_the_floors(built):
    rows = _read(built / "tables" / "ladder.csv")
    assert [(r["rung"], r["model"], r["format"]) for r in rows] == [
        ("old @128", "old B (v1.5)", "key=value (v1.5)"),
        ("new tokenizer", "new B", "function"),
        ("new tokenizer", "new B", "JSON"),
        ("no pretraining", "random-init", "function"),
        ("no pretraining", "random-init", "JSON"),
        ("zero-shot, 270M", "FunctionGemma 270M", "native"),  # the ticket 15 rerun, not the ticket 03 row
        ("floor", "uniform-random-tool", ""),
    ]
    assert [r["ceiling_exact"] for r in rows[1:]] == ["1.0", "1.0", "1.0", "1.0", "", ""]  # chosen tokenizer
    remeasure = _read(built / "tables" / "remeasure.csv")
    assert [r["model"] for r in remeasure] == [REMEASURE[0]["model"], REMEASURE[2]["model"], "uniform-random-tool"]


def test_main_comparisons_skip_missing_models(built):
    tests = {r["id"]: r for r in _read(built / "tables" / "tests_main.csv")}
    # Only the pairs whose models exist in the tree: JSON vs func on new B, new B vs random x 2 formats.
    assert set(tests) == {"json_vs_func_newB", "newB_vs_random_json_v2", "newB_vs_random_func_v1"}
    vs_random = tests["newB_vs_random_func_v1"]
    assert float(vs_random["diff"]) == pytest.approx(0.625 - 0.25)
    assert vs_random["mcnemar_p_s1"] and vs_random["mcnemar_p_s2"]


def test_subsets_table_splits_single_multi_and_relative_date(built):
    rows = {(r["family"], r["format"], r["subset"]): r for r in _read(built / "tables" / "subsets.csv")}
    assert float(rows[("newB", "json_v2", "multi")]["exact_call_mean"]) == pytest.approx(0.5)
    assert float(rows[("newB", "json_v2", "single")]["exact_call_mean"]) == pytest.approx(1.0)
    assert rows[("newB", "json_v2", "relative_only_date")]["n"] == "1"


def test_qualitative_examples_come_from_the_headline_run(built):
    text = (built / "qualitative.md").read_text(encoding="utf-8")
    assert "newB-func_v1-s1" in text
    assert "command r4" in text  # the only non-exact row of the headline run (missing call: wrong_tool)
    # An empty bucket keeps its heading; no new-model row is wrong in every run.
    assert text.endswith("## unparsed (0 of 4 rows)\n\n## Rows every new-model run gets wrong\n\n"
                         "0 of 4 eval rows are wrong in all 4 new A/B/C runs (best checkpoints). First 3 by id:\n\n")


def test_paired_tests_use_the_rows_both_models_were_scored_on(built):
    ablation = _tests(built)["toollist_vs_newB_func_v1"]
    # Tool list (s1) vs new B s1 on r1-r3 only: 2/3 vs 3/3.
    assert (ablation["seeds_a"], ablation["seeds_b"], ablation["n_rows"]) == ("1", "1", "3")
    assert float(ablation["diff"]) == pytest.approx(2 / 3 - 1)
    assert ablation["clear"] == "False"


def test_qualitative_buckets_name_the_first_failure(outcomes):
    text = (outcomes / "qualitative.md").read_text(encoding="utf-8")
    sections = dict(re.findall(r"^## (\w+) \((\d+) of 9 rows\)", text, flags=re.M))
    # Wrong tool includes an invented name; unparsed includes cut-off and empty output.
    assert sections == {"exact": "4", "wrong_args": "1", "wrong_tool": "2", "unparsed": "2"}
    # The rows drawn under each heading: at most 2 per bucket, each in its own bucket.
    drawn = {
        heading: re.findall(r"^### `(q\d)`", body, flags=re.M)
        for heading, body in re.findall(r"^## (\w+) \(.*?\n(.*?)(?=^## )", text, flags=re.M | re.S)
    }
    assert drawn == {"exact": ["q2", "q3"], "wrong_args": ["q5"], "wrong_tool": ["q6", "q7"], "unparsed": ["q8", "q9"]}


def test_qualitative_draw_is_seeded_and_independent_of_record_order(outcomes, tmp_path):
    shuffled = _build_outcomes(tmp_path / "reversed", reverse=True)
    assert (shuffled / "qualitative.md").read_text(encoding="utf-8") == (outcomes / "qualitative.md").read_text(encoding="utf-8")


def test_a_difference_is_clear_when_its_ci_excludes_zero_and_some_side_has_several_seeds(outcomes, built):
    tests = _tests(outcomes)
    several_seeds = tests["newB_vs_random_func_v1"]  # 1 seed vs 2 seeds
    one_seed_each = tests["toollist_vs_newB_func_v1"]  # 1 seed vs 1 seed
    for row in (several_seeds, one_seed_each):
        assert float(row["ci_low"]) > 0  # both intervals exclude 0
    assert (several_seeds["seeds_a"], several_seeds["seeds_b"], several_seeds["clear"]) == ("1", "2", "True")
    assert (one_seed_each["seeds_a"], one_seed_each["seeds_b"], one_seed_each["clear"]) == ("1", "1", "False")
    for row in _tests(built).values():
        if row["seeds_a"] != "1" or row["seeds_b"] != "1":
            assert row["clear"] == str(float(row["ci_low"]) > 0 or float(row["ci_high"]) < 0), row["id"]


def test_is_clear_needs_an_interval_without_zero_and_more_than_one_seed_on_some_side():
    row = {"ci_low": 0.01, "ci_high": 0.05, "seeds_a": 3, "seeds_b": 3}
    assert is_clear(row)
    assert not is_clear({**row, "ci_low": -0.01})
    assert not is_clear({**row, "seeds_a": 1, "seeds_b": 1})
    assert is_clear({**row, "seeds_a": 3, "seeds_b": 1})  # e.g. new B vs zero-shot FunctionGemma


def test_per_tool_figure_without_a_function_style_model_fails_with_a_clear_error(tmp_path):
    eval_root, runs_root = tmp_path / "eval", tmp_path / "runs"
    _write_run(eval_root, runs_root, "newB-json_v2-s1", ROWS, [_render("json_v2", p) for p in PREDICTIONS["newB-json_v2-s1"]])
    with pytest.raises(ValueError, match="per-tool figure: no function-style or FunctionGemma model"):
        build_results(eval_root, runs_root, tmp_path / "v2", n_resamples=10)


def test_a_same_seed_comparison_without_a_shared_seed_scores_every_seed(tmp_path):
    # The tool-list ablation compares the same seeds only; with no seed in common both sides
    # fall back to all their seeds, as before, and no McNemar pair is formed.
    eval_root, runs_root = tmp_path / "eval", tmp_path / "runs"
    for name in ("newB-func_v1-s1", "newB-tools-func_v1-s2"):
        _write_run(eval_root, runs_root, name, ROWS, [_render(name, p) for p in PREDICTIONS["newB-func_v1-s1"]])

    build_results(eval_root, runs_root, tmp_path / "v2", n_resamples=10)

    row = _tests(tmp_path / "v2")["toollist_vs_newB_func_v1"]
    assert (row["seeds_a"], row["seeds_b"], row["n_rows"], row["mcnemar_seeds_p05"]) == ("0", "0", "4", "0/0")
    assert (float(row["mean_a"]), float(row["mean_b"])) == (0.75, 0.75)
