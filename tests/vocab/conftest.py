import json
import os
import pytest

TOKENIZER_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "tokenizer")


@pytest.fixture(scope="session")
def vocab():
    with open(os.path.join(TOKENIZER_DIR, "vocab.json")) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def word_level_vocab():
    with open(os.path.join(TOKENIZER_DIR, "word_level.json")) as f:
        return json.load(f)
