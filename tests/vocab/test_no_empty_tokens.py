def test_no_empty_tokens(vocab):
    empty = [t for t in vocab if t == ""]
    assert not empty, "Empty string token found in vocab.json"
