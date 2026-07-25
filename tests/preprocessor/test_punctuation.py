import pytest


@pytest.mark.parametrize("text,must_not_contain_chars", [
    ("make it smile!",         ["!"]),
    ("happy, excited dog.",    [",", "."]),
    ("wag the tail!!!",        ["!"]),
    ("open mouth (wide)",      ["(", ")"]),
    ("tilt head -- right",     ["-"]),
    ("raise eyebrows??",       ["?"]),
])
def test_punctuation_removed(p, text, must_not_contain_chars):
    result = " ".join(p.preprocess(text))
    for ch in must_not_contain_chars:
        assert ch not in result, f"Punctuation {ch!r} found in output for {text!r}"


def test_apostrophe_in_contraction_not_in_output(p):
    # After contraction expansion, no raw apostrophes should remain
    result = " ".join(p.preprocess("don't make it sad"))
    assert "'" not in result
