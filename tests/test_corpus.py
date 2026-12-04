from babyactionlm.corpus import LeakageChecker, clean_text, nfkc_changes

PG_RAW = (
    "The Project Gutenberg eBook of Test\n"
    "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
    "\n"
    "The ﬁrst line … with a non breaking\n"
    "space and a full-width Ａ and ½ cup.\n"
    "\n"
    "[Illustration: a picture]\n"
    "\n"
    "Second para-\n"
    "graph here.\n"
    "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
    "License text that must go.\n"
)


def test_clean_text_strips_boilerplate_and_reflows_but_never_normalizes_unicode():
    assert clean_text(PG_RAW) == (
        "The ﬁrst line … with a non breaking space and a full-width Ａ and ½ cup."
        "\n\nSecond paragraph here.\n"
    )


def test_nfkc_changes_counts_only_characters_nfkc_would_rewrite():
    text = "\ufb01 \ufb01 caf\u00e9 \u2026 \u201cquote\u201d \u00a0 @ 3:45"
    # ligature x2, ellipsis, NBSP change; e-acute (already composed), curly quotes, @ and digits do not.
    assert nfkc_changes(text) == {"\ufb01": 2, "\u2026": 1, "\u00a0": 1}


COMMANDS = [
    "Please send an email to Anna about the budget meeting tomorrow at 3pm.",
    "Turn on the flashlight.",
]


def test_leakage_checker_drops_lines_sharing_an_8gram_and_keeps_shorter_overlaps():
    checker = LeakageChecker(COMMANDS)
    text = (
        "He said: PLEASE send an email, to Anna about the budget now.\n"  # 8 shared words, other case/punctuation
        "Then send an email to Anna about the weather.\n"  # 6 shared words only
        "Turn on the flashlight.\n"  # whole command, but shorter than 8 words
    )
    kept, dropped = checker.drop_leaking_lines(text)
    assert dropped == ["He said: PLEASE send an email, to Anna about the budget now."]
    assert kept == "Then send an email to Anna about the weather.\nTurn on the flashlight.\n"


def test_overlap_report_counts_commands_sharing_a_5gram_without_failing():
    checker = LeakageChecker(COMMANDS + ["Send an email to Anna about lunch."])
    report = checker.overlap_report(
        ["I will send an email to Anna soon.", "Send an email to Anna today.", "Nothing shared here at all."]
    )
    # "send an email to anna" is in commands 0 and 2; command 1 shares nothing.
    assert report.commands_hit == 2
    assert report.lines_hit == 2
    assert report.examples == [("send an email to anna", 2)]


def test_clean_text_without_pg_markers_drops_junk_lines_and_keeps_double_dashes():
    raw = "Title\n-----\n[Plate 3: a map]\n\nAn em--\ndash and a con\x07trol char,\nsplit-\nword.\n\n\n"
    assert clean_text(raw) == "Title\n\nAn em-- dash and a control char, splitword.\n"
