import pytest


@pytest.mark.parametrize("text,expected", [
    (
        "Don't make the doggo FURIOUS please!",
        ["not", "make", "dog", "angry"]
    ),
    (
        "make it smile and wag the tail",
        ["make", "smile", "and", "wag", "tail"]
    ),
    (
        "the pup should look very tired",
        ["dog", "look", "very", "sleepy"]
    ),
    (
        "close its eyes slightly",
        ["close", "eyes", "slightly"]
    ),
    (
        "stop wagging and droop the ears",
        ["stop", "wag", "and", "droop", "ears"]
    ),
    (
        "tilt head right",
        ["tilt", "head", "right"]
    ),
    (
        "raise eyebrows and open mouth wide",
        ["raise", "eyebrows", "and", "open", "mouth", "wide"]
    ),
    (
        "i want you to make it grin",
        ["make", "smile"]
    ),
    (
        "make the dog look super excited",
        ["make", "dog", "look", "very", "excited"]
    ),
    (
        "reset",
        ["reset"]
    ),
])
def test_full_pipeline(p, text, expected):
    assert p.preprocess(text) == expected


def test_empty_string_returns_empty_list(p):
    assert p.preprocess("") == []


def test_only_stop_words_returns_empty(p):
    assert p.preprocess("the a an please") == []


def test_output_is_list_of_strings(p):
    result = p.preprocess("make it happy")
    assert isinstance(result, list)
    assert all(isinstance(w, str) for w in result)


def test_no_empty_strings_in_output(p):
    result = p.preprocess("make   it   happy")
    assert "" not in result
