import pytest


@pytest.mark.parametrize("text,expected", [
    ("MAKE IT HAPPY",       ["make", "happy"]),
    ("Make It Smile",       ["make", "smile"]),
    ("ANGRY DOG",           ["angry", "dog"]),
    ("Tilt Head RIGHT",     ["tilt", "head", "right"]),
])
def test_lowercase(p, text, expected):
    assert p.preprocess(text) == expected
