def test_all_word_level_tokens_present(vocab, word_level_vocab):
    missing = [t for t in word_level_vocab if t not in vocab]
    assert not missing, f"Word-level tokens missing from vocab.json: {missing}"
