from babyactionlm.data import to_records
from babyactionlm.preflight import run_preflight

DEVELOPER = (
    "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2025-06-04T15:29:23\n"
    "Day of week is Wednesday\n"
)


class CharTokenizer:
    """One token per character, so lengths are easy to reason about."""

    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def _row(query):
    return {
        "metadata": "train",
        "tools": [],
        "messages": [
            {"role": "developer", "content": DEVELOPER},
            {"role": "user", "content": f"Map {query}"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "show_map", "arguments": {"query": query}}}]},
        ],
    }


def test_preflight_splits_main_exclusions_from_tool_list_extras():
    # Prompt without tools ~ 60 chars + 2x query; the tool list adds ~250 chars.
    records = to_records([_row("a"), _row("b" * 150), _row("c" * 300)])

    result = run_preflight(records, {"chars": CharTokenizer()}, max_length=512)

    assert result["main_exclusions"] == ["mobile-actions-000002"]
    assert result["ablation_extra_exclusions"] == ["mobile-actions-000001"]
    by_key = {s["setting"]: s for s in result["settings"]}
    assert set(by_key) == {
        "chars/json_v2/no_tools", "chars/json_v2/tools", "chars/func_v1/no_tools", "chars/func_v1/tools",
    }
    assert [row["id"] for row in by_key["chars/func_v1/no_tools"]["excluded"]] == ["mobile-actions-000002"]
