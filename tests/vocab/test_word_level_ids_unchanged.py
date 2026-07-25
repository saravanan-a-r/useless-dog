def test_word_level_ids_unchanged(vocab, word_level_vocab):
    mismatched = [
        (token, word_level_vocab[token], vocab[token])
        for token in word_level_vocab
        if vocab.get(token) != word_level_vocab[token]
    ]
    assert not mismatched, (
        f"Word-level token IDs changed in vocab.json: {mismatched}"
    )
