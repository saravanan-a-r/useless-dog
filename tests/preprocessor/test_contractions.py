import pytest


@pytest.mark.parametrize("text,must_contain", [
    ("don't make it angry",      ["not", "make", "angry"]),
    ("it's looking sad",         ["looking", "sad"]),
    ("i'm happy",                ["happy"]),
    ("don't close the eyes",     ["not", "close", "eyes"]),
    ("won't stop wagging",       ["not", "stop", "wag"]),
    ("it'll look excited",       ["look", "excited"]),
    ("let's make it smile",      ["make", "smile"]),
])
def test_contractions_expanded(p, text, must_contain):
    result = p.preprocess(text)
    for token in must_contain:
        assert token in result, f"Expected {token!r} in output for {text!r}, got {result}"
