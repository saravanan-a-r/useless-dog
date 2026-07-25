import pytest


@pytest.mark.parametrize("text,removed", [
    ("please make it happy",         ["please"]),
    ("can you make the dog smile",   ["can", "you", "the"]),
    ("i want it to look angry",      ["i", "want", "to"]),
    ("a very happy dog",             ["a"]),
    ("the tail should wag",          ["the", "should"]),
    ("make the dog smile",           ["the"]),
])
def test_stop_words_removed(p, text, removed):
    result = p.preprocess(text)
    for word in removed:
        assert word not in result, f"Stop word {word!r} found in output for {text!r}"


@pytest.mark.parametrize("text,kept", [
    ("do not make it angry",     ["not"]),
    ("smile more now",           ["more", "now"]),
    ("wag less",                 ["less"]),
    ("stop wagging",             ["stop"]),
    ("smile and wag also",       ["and", "also"]),
    ("not too excited",          ["not", "too"]),
    ("never angry",              ["never"]),
    ("reset",                    ["reset"]),
])
def test_important_words_kept(p, text, kept):
    result = p.preprocess(text)
    for word in kept:
        assert word in result, f"Important word {word!r} missing from output for {text!r}"
