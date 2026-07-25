def test_wordpiece_tokens_are_offset(vocab, word_level_vocab):
    word_vocab_size = len(word_level_vocab)
    wp_special = {"[PAD]", "[UNK]", "[START]", "[END]", "[SEP]"}

    wordpiece_tokens = {
        t: idx for t, idx in vocab.items()
        if t not in word_level_vocab and t not in wp_special
    }

    below_offset = {t: idx for t, idx in wordpiece_tokens.items() if idx < word_vocab_size}
    assert not below_offset, (
        f"WordPiece tokens found below offset ({word_vocab_size}): {below_offset}"
    )
