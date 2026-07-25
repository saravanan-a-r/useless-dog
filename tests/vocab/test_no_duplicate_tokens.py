def test_no_duplicate_tokens(vocab):
    tokens = list(vocab.keys())
    assert len(tokens) == len(set(tokens)), "Duplicate tokens found in vocab.json"
