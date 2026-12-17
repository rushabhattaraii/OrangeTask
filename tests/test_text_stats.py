from replyrank import text_stats as ts


def test_n_tokens_counts_menu_separator_as_space():
    assert ts.n_tokens("Open Settings > Billing now.") == 4


def test_sentences_ignore_steps_block():
    text = "First one. Second one!\n\nSteps:\n- Do this.\n- Do that."
    assert ts.sentences(text) == ["First one.", "Second one!"]


def test_bullets_dash_and_numbered():
    text = "Intro.\n\nSteps:\n- a\n- b\n1. c\n2) d"
    assert ts.n_bullets(text) == 4


def test_hedges_case_insensitive():
    assert ts.n_hedges("I think so. Possibly, yes. PERHAPS not.") == 3


def test_specifics_numbers_and_menu_paths():
    text = "Open Settings > Billing and wait 5 minutes or 2.5 hours."
    assert ts.n_specifics(text) == 3


def test_keyword_overlap_share_of_sentences():
    reply = "Your invoice is ready. Thanks for waiting. The refund is done."
    assert ts.keyword_overlap(reply, ("invoice", "refund")) == 2 / 3


def test_keyword_overlap_empty_reply():
    assert ts.keyword_overlap("", ("invoice",)) == 0.0


def test_repetition_rate():
    assert ts.repetition_rate("A b. A b. C d.") == 1 / 3
