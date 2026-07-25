def test_vocab_size_in_expected_range(vocab):
    size = len(vocab)
    assert 500 <= size <= 2000, f"Vocab size {size} is outside expected range [500, 2000]"
