from fakenews.preprocess import (basic_clean, full_clean, normalize_punct, prepare_document,
                                 strip_leaky_patterns, clean_field)


def test_dateline_removed():
    out = strip_leaky_patterns("WASHINGTON (Reuters) - Foo")
    assert out == "Foo"
    assert "reuters" not in out.lower()


def test_stray_reuters_removed():
    assert "reuters" not in strip_leaky_patterns("Said Reuters on Monday").lower()


def test_apostrophe_variants_equal():
    a = prepare_document("", "Trumpâ€™s plan")  # mojibake as in True.csv
    b = prepare_document("", "Trump s plan")                     # Fake.csv style
    c = prepare_document("", "Trump’s plan")
    assert a == b == c == "trump s plan"


def test_couldnt_variants():
    assert prepare_document("", "couldnâ€™t") == prepare_document("", "couldn t") == "couldn t"


def test_urls_and_handles_removed():
    s = strip_leaky_patterns("see https://x.com/a and www.y.org pic.twitter.com/abc @realUser now")
    assert "http" not in s and "www" not in s and "twitter" not in s and "@" not in s
    assert "realUser" not in s


def test_trailer_removed():
    assert strip_leaky_patterns("Story ends. Featured image via Getty").strip() == "Story ends."


def test_dashes_and_whitespace():
    assert normalize_punct("a —  b–c") == "a - b-c"


def test_basic_and_full_clean():
    assert basic_clean("Room 101  Now") == "room 000 now"
    assert full_clean("The 2 cats ran to a house!") == "cats ran house"


def test_clean_field_leading_space_title():
    assert clean_field(" Hello") == "Hello"


def test_missing_space_after_stop_fixed():
    assert clean_field("said.The end") == "said. The end"


def test_us_abbreviation_untouched():
    assert clean_field("U.S. officials") == "U.S. officials"


def test_dateline_then_spaced_dash():
    assert clean_field("WASHINGTON (Reuters) - Foo - bar") == "Foo bar"


def test_caps_tag_removed():
    assert clean_field("Trump Rants (VIDEO)") == "Trump Rants"


def test_artifact_normalisation_can_be_disabled():
    assert clean_field("said.The end", normalize_artifacts=False) == "said.The end"
    assert clean_field("Trump Rants (VIDEO)", normalize_artifacts=False) == "Trump Rants (VIDEO)"


def test_title_only_mode():
    from fakenews.preprocess import build_document
    assert build_document("T", "body", "title") == "T"
