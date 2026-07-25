import pytest


# Emotion synonyms
@pytest.mark.parametrize("word,expected", [
    ("furious",    "angry"),
    ("mad",        "angry"),
    ("irritated",  "angry"),
    ("melancholy", "sad"),
    ("gloomy",     "sad"),
    ("miserable",  "sad"),
    ("thrilled",   "excited"),
    ("pumped",     "excited"),
    ("drowsy",     "sleepy"),
    ("exhausted",  "sleepy"),
    ("shocked",    "surprised"),
    ("startled",   "surprised"),
    ("cheerful",   "happy"),
    ("elated",     "excited"),
    ("terrified",  "scared"),
    ("serene",     "calm"),
    ("tranquil",   "calm"),
])
def test_emotion_synonyms(p, word, expected):
    result = p.preprocess(f"make dog {word}")
    assert expected in result, f"Expected {expected!r} for synonym {word!r}, got {result}"


# Action synonyms
@pytest.mark.parametrize("word,expected", [
    ("wiggle",   "wag"),
    ("wagging",  "wag"),
    ("grin",     "smile"),
    ("smiling",  "smile"),
    ("scowl",    "frown"),
    ("lifting",  "raise"),
    ("dropping", "lower"),
    ("shutting", "close"),
    ("perking",  "perk"),
    ("blushing", "blush"),
])
def test_action_synonyms(p, word, expected):
    result = p.preprocess(f"dog {word} tail")
    assert expected in result, f"Expected {expected!r} for synonym {word!r}, got {result}"


# Subject synonyms
@pytest.mark.parametrize("word,expected", [
    ("doggo",  "dog"),
    ("puppy",  "dog"),
    ("pup",    "dog"),
    ("pooch",  "dog"),
    ("pupper", "dog"),
    ("canine", "dog"),
])
def test_subject_synonyms(p, word, expected):
    result = p.preprocess(f"make {word} happy")
    assert expected in result, f"Expected {expected!r} for subject {word!r}, got {result}"


# Intensity synonyms
@pytest.mark.parametrize("word,expected", [
    ("extremely", "very"),
    ("super",     "very"),
    ("really",    "very"),
    ("incredibly","very"),
    ("kinda",     "slightly"),
    ("fairly",    "slightly"),
])
def test_intensity_synonyms(p, word, expected):
    result = p.preprocess(f"make dog {word} happy")
    assert expected in result, f"Expected {expected!r} for intensity {word!r}, got {result}"
