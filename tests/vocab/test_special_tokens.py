import pytest


@pytest.mark.parametrize("token,expected_id", [
    ("[PAD]",   0),
    ("[UNK]",   1),
    ("[START]", 2),
    ("[END]",   3),
    ("[SEP]",   4),
])
def test_special_token_ids(vocab, token, expected_id):
    assert token in vocab, f"Special token {token!r} missing from vocab.json"
    assert vocab[token] == expected_id, (
        f"Expected {token!r} = {expected_id}, got {vocab[token]}"
    )
