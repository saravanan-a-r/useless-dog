def test_all_ids_are_integers(vocab):
    non_int = {t: idx for t, idx in vocab.items() if not isinstance(idx, int)}
    assert not non_int, f"Non-integer IDs found in vocab.json: {non_int}"
