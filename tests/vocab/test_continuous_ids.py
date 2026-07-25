def test_continuous_ids(vocab):
    ids = sorted(vocab.values())
    expected = list(range(len(ids)))
    gaps = set(expected) - set(ids)
    assert ids == expected, f"IDs are not continuous. Gaps found: {gaps}"
