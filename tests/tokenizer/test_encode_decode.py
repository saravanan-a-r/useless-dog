"""
Tests for HybridTokenizer encode and decode methods.
Covers sentence → IDs and IDs → tokens round trips.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from tokenizer.word_tokenizer import WordTokenizer
from tokenizer.wordpiece_tokenizer import WordPieceTokenizer
from tokenizer.hybrid_tokenizer import HybridTokenizer


@pytest.fixture(scope="module")
def ht():
    wt = WordTokenizer()
    wp = WordPieceTokenizer()
    wp.load()
    return HybridTokenizer(wt, wp)


# ------------------------------------------------------------------
# Encode: output structure
# ------------------------------------------------------------------

def test_encode_returns_required_keys(ht):
    result = ht.encode("make it happy")
    assert "input_ids" in result
    assert "attention_mask" in result
    assert "token_count" in result


def test_encode_output_length_equals_max_seq_len(ht):
    result = ht.encode("make it happy")
    assert len(result["input_ids"]) == ht.max_seq_len
    assert len(result["attention_mask"]) == ht.max_seq_len


def test_encode_attention_mask_matches_padding(ht):
    result = ht.encode("make it happy")
    for i, (id_, mask) in enumerate(zip(result["input_ids"], result["attention_mask"])):
        if id_ == 0:  # [PAD]
            assert mask == 0, f"Position {i} is [PAD] but attention_mask is 1"
        else:
            assert mask == 1, f"Position {i} is a real token but attention_mask is 0"


# ------------------------------------------------------------------
# Encode: special tokens in correct positions
# ------------------------------------------------------------------

def test_encode_starts_with_start_token(ht):
    result = ht.encode("make it happy")
    assert result["input_ids"][0] == 2, "First token should be [START] (ID=2)"


def test_encode_contains_sep_and_end(ht):
    result = ht.encode("make it happy")
    ids = result["input_ids"]
    assert 4 in ids, "[SEP] (ID=4) missing from encoded output"
    assert 3 in ids, "[END] (ID=3) missing from encoded output"


def test_encode_sep_before_end(ht):
    result = ht.encode("make it happy")
    ids = result["input_ids"]
    assert ids.index(4) < ids.index(3), "[SEP] should appear before [END]"


# ------------------------------------------------------------------
# Encode: known vs unknown words
# ------------------------------------------------------------------

@pytest.mark.parametrize("sentence,expected_token", [
    ("make it happy",     "happy"),
    ("wag the tail",      "tail"),
    ("tilt head right",   "right"),
    ("close the eyes",    "eyes"),
    ("make it excited",   "excited"),
])
def test_encode_known_words_present(ht, sentence, expected_token):
    result = ht.encode(sentence)
    expected_id = ht.wt.vocab[expected_token]
    assert expected_id in result["input_ids"], (
        f"Expected token {expected_token!r} (ID={expected_id}) not found in encoded output for {sentence!r}"
    )


def test_encode_unknown_word_uses_wordpiece(ht):
    # "flabbergasted" is not in word vocab → must produce more than 1 subword token
    result_known   = ht.encode("make it happy")
    result_unknown = ht.encode("make it flabbergasted")
    # flabbergasted produces multiple subword pieces so token_count should be higher
    assert result_unknown["token_count"] > result_known["token_count"]


# ------------------------------------------------------------------
# Decode: IDs back to tokens
# ------------------------------------------------------------------

def test_decode_returns_list_of_strings(ht):
    result = ht.encode("make it happy")
    tokens = ht.decode(result["input_ids"])
    assert isinstance(tokens, list)
    assert all(isinstance(t, str) for t in tokens)


@pytest.mark.parametrize("sentence,expected_tokens", [
    ("make it happy",         ["make", "it", "happy"]),
    ("wag the tail",          ["wag", "the", "tail"]),
    ("smile and tilt head",   ["smile", "and", "tilt", "head"]),
    ("close the eyes",        ["close", "the", "eyes"]),
    ("make it very excited",  ["make", "it", "very", "excited"]),
])
def test_decode_contains_expected_tokens(ht, sentence, expected_tokens):
    result = ht.encode(sentence)
    decoded = ht.decode(result["input_ids"])
    for token in expected_tokens:
        assert token in decoded, (
            f"Expected token {token!r} in decoded output for {sentence!r}, got {decoded}"
        )


def test_decode_contains_special_tokens(ht):
    result = ht.encode("make it happy")
    decoded = ht.decode(result["input_ids"])
    assert "[START]" in decoded
    assert "[SEP]"   in decoded
    assert "[END]"   in decoded
    assert "[PAD]"   in decoded


# ------------------------------------------------------------------
# Round trip: sentence → IDs → tokens → verify no data loss
# ------------------------------------------------------------------

@pytest.mark.parametrize("sentence", [
    "make it happy",
    "now also wag the tail",
    "close the eyes and tilt head right",
    "make it very angry",
    "smile and raise eyebrows",
    "stop wagging",
    "make it look excited",
    "tilt head left slightly",
])
def test_round_trip_no_unk_for_known_sentences(ht, sentence):
    result = ht.encode(sentence)
    decoded = ht.decode(result["input_ids"])
    # None of the real content tokens should decode to [UNK]
    real_tokens = decoded[:result["token_count"]]
    assert "[UNK]" not in real_tokens, (
        f"[UNK] found in decoded output for known sentence {sentence!r}: {real_tokens}"
    )
