def test_no_duplicate_ids(vocab):
    ids = list(vocab.values())
    assert len(ids) == len(set(ids)), "Duplicate IDs found in vocab.json"
