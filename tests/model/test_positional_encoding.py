import torch


def test_output_shape(pos_enc, dummy_input_ids, config):
    output = pos_enc(dummy_input_ids)
    assert output.shape == (
        config["batch_size"],
        config["max_seq_len"],
        config["embed_dim"],
    ), f"Expected {(config['batch_size'], config['max_seq_len'], config['embed_dim'])}, got {output.shape}"


def test_different_positions_have_different_vectors(pos_enc, dummy_input_ids):
    output = pos_enc(dummy_input_ids)
    # Position 0 and position 1 vectors should not be identical
    assert not torch.allclose(output[0, 0], output[0, 1]), \
        "Position 0 and position 1 have identical vectors"


def test_same_position_same_vector_across_batch(pos_enc, dummy_input_ids):
    output = pos_enc(dummy_input_ids)
    # Position 0 should be identical across all batch items
    assert torch.allclose(output[0, 0], output[1, 0]), \
        "Same position produces different vectors across batch items"


def test_learnable_parameters_count(pos_enc, config):
    expected = config["max_seq_len"] * config["embed_dim"]
    actual = sum(p.numel() for p in pos_enc.parameters())
    assert actual == expected, f"Expected {expected} params, got {actual}"


def test_output_dtype_is_float32(pos_enc, dummy_input_ids):
    output = pos_enc(dummy_input_ids)
    assert output.dtype == torch.float32, f"Expected float32, got {output.dtype}"
