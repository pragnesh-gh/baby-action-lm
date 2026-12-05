from babyactionlm.data import MobileActionRecord
from babyactionlm.evaluate_v2 import Generation, prediction_record, score_predictions
from babyactionlm.functiongemma import NATIVE_OUTPUT, cut_at_stop, parse_calls, render_prompt

DEVELOPER = (
    "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2024-09-15T17:35:19\n"
    "Day of week is Sunday\n"
    "You are a model that can do function calling with the following functions\n"
)


def _record(command="Turn on the flashlight and show Berlin.", gold=None):
    tools = [
        {
            "function": {
                "name": "turn_on_flashlight",
                "description": "Turns the flashlight on.",
                "parameters": {"type": "OBJECT", "properties": {"query": None}, "required": None},
            }
        },
        {
            "function": {
                "name": "show_map",
                "description": "Shows a location on the map.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {"type": "STRING", "description": "The place."},
                        "body": None,
                        "alpha": {"type": "STRING", "description": "Sorts first."},
                    },
                    "required": ["query"],
                },
            }
        },
    ]
    gold = gold or [
        {"function": {"name": "turn_on_flashlight", "arguments": {"query": None}}},
        {"function": {"name": "show_map", "arguments": {"query": "Berlin", "body": None}}},
    ]
    return MobileActionRecord(
        id="r1",
        split="eval",
        tools=tools,
        messages=[
            {"role": "developer", "content": DEVELOPER},
            {"role": "user", "content": command},
            {"role": "assistant", "content": None, "tool_calls": gold},
        ],
    )


DECLARATIONS = (
    "<start_function_declaration>declaration:turn_on_flashlight{description:<escape>Turns the flashlight on.<escape>,"
    "parameters:{type:<escape>OBJECT<escape>}}<end_function_declaration>"
    "<start_function_declaration>declaration:show_map{description:<escape>Shows a location on the map.<escape>,"
    "parameters:{properties:{alpha:{description:<escape>Sorts first.<escape>,type:<escape>STRING<escape>},"
    "query:{description:<escape>The place.<escape>,type:<escape>STRING<escape>}},"
    "required:[<escape>query<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>"
)


def test_render_prompt_keeps_dataset_developer_text_and_native_declarations():
    assert render_prompt(_record()) == (
        "<bos><start_of_turn>developer\n"
        "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2024-09-15T17:35:19\n"
        "Day of week is Sunday\n"
        "You are a model that can do function calling with the following functions"
        + DECLARATIONS
        + "<end_of_turn>\n"
        "<start_of_turn>user\nTurn on the flashlight and show Berlin.<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def test_render_prompt_ollama_variant_adds_ollamas_default_line():
    # Ollama's renderer appends its own instruction line when the system text differs from it.
    prompt = render_prompt(_record(), ollama_default_line=True)
    assert "the following functions\nYou can do function calling with the following functions:<start_function_declaration>" in prompt


def test_parse_calls_reads_every_call_and_keeps_escaped_strings_verbatim():
    text = (
        "<start_function_call>call:create_contact{first_name:<escape>Lena<escape>,"
        "phone_number:<escape>+359 888 123 456<escape>}<end_function_call>"
        "<start_function_call>call:send_email{body:<escape>Hi, see {notes}: done.<escape>,"
        "to:<escape>a@b.com<escape>}<end_function_call>"
    )
    calls = parse_calls(text)
    assert [(c.name, c.arguments) for c in calls] == [
        ("create_contact", {"first_name": "Lena", "phone_number": "+359 888 123 456"}),
        ("send_email", {"body": "Hi, see {notes}: done.", "to": "a@b.com"}),
    ]
    assert all(c.parsed for c in calls)


def test_parse_calls_handles_no_argument_calls_and_unescaped_values():
    calls = parse_calls("<start_function_call>call:turn_on_flashlight{}<end_function_call>"
                        "<start_function_call>call:show_map{query: Berlin }<end_function_call>")
    assert [(c.name, c.arguments) for c in calls] == [("turn_on_flashlight", {}), ("show_map", {"query": "Berlin"})]


def test_parse_calls_keeps_the_name_of_a_cut_off_call_but_marks_it_unparsed():
    calls = parse_calls("<start_function_call>call:show_map{query:<escape>Ber")
    assert len(calls) == 1
    assert calls[0].name == "show_map"
    assert not calls[0].parsed


def test_parse_calls_returns_nothing_for_a_plain_text_refusal():
    assert parse_calls("I cannot help with that.") == []


def test_cut_at_stop_drops_the_first_stop_token_and_everything_after_it():
    assert cut_at_stop([48, 7, 49, 50, 48, 9], stop_ids={1, 50, 106}) == ([48, 7, 49], True)


def test_cut_at_stop_without_a_stop_token_keeps_everything_and_reports_no_eos():
    assert cut_at_stop([48, 7, 49], stop_ids={1, 50, 106}) == ([48, 7, 49], False)


def test_score_predictions_scores_all_calls_with_ticket_02_metrics_and_subset_tags():
    multi = _record()
    relative = _record(
        command="Show the cafe tomorrow.",
        gold=[{"function": {"name": "show_map", "arguments": {"query": "cafe", "datetime": "2024-09-16T09:00:00"}}}],
    )
    rows = [
        prediction_record(
            multi,
            render_prompt(multi),
            "<start_function_call>call:turn_on_flashlight{}<end_function_call>"
            "<start_function_call>call:show_map{query:<escape>Berlin<escape>}<end_function_call>",
            Generation([], n_generated=20, no_eos=False),
            NATIVE_OUTPUT,
        ),
        prediction_record(
            relative,
            render_prompt(relative),
            "<start_function_call>call:show_map{query:<escape>caf",
            Generation([], n_generated=512, no_eos=True),
            NATIVE_OUTPUT,
        ),
    ]

    scores = score_predictions(rows, NATIVE_OUTPUT)

    summary = scores["summary"]
    assert summary["n"] == 2
    assert summary["exact_call"] == 0.5  # the cut-off call breaks exact for its row
    assert summary["tool_accuracy"] == 1.0  # but its tool name still counts (D-02c)
    assert summary["no_eos_rate"] == 0.5
    assert scores["by_tag"]["multi"]["exact_call"] == 1.0
    assert scores["by_tag"]["relative_only_date"]["n"] == 1
