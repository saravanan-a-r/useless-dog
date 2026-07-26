import torch


# ------------------------------------------------------------------
# Shape tests
# ------------------------------------------------------------------

def test_output_shape(embeddings, dummy_input_ids, dummy_state, config):
    output = embeddings(dummy_input_ids, dummy_state)
    expected = (config["batch_size"], 1 + config["max_seq_len"], config["embed_dim"])
    assert output.shape == expected, f"Expected {expected}, got {output.shape}"


def test_output_dtype_is_float32(embeddings, dummy_input_ids, dummy_state):
    output = embeddings(dummy_input_ids, dummy_state)
    assert output.dtype == torch.float32, f"Expected float32, got {output.dtype}"


# ------------------------------------------------------------------
# State token tests
# ------------------------------------------------------------------

def test_state_token_is_at_position_0(embeddings, dummy_input_ids, config):
    # Two different states should produce different position-0 vectors
    state_a = torch.zeros(config["batch_size"], config["state_dim"])
    state_b = torch.ones(config["batch_size"], config["state_dim"])

    out_a = embeddings(dummy_input_ids, state_a)
    out_b = embeddings(dummy_input_ids, state_b)

    assert not torch.allclose(out_a[:, 0, :], out_b[:, 0, :]), \
        "Position 0 (state token) should differ for different states"


def test_text_tokens_unaffected_by_state_change(embeddings, dummy_input_ids, config):
    # Changing state should NOT change positions 1 onwards (text tokens)
    state_a = torch.zeros(config["batch_size"], config["state_dim"])
    state_b = torch.ones(config["batch_size"], config["state_dim"])

    out_a = embeddings(dummy_input_ids, state_a)
    out_b = embeddings(dummy_input_ids, state_b)

    assert torch.allclose(out_a[:, 1:, :], out_b[:, 1:, :]), \
        "Text token embeddings (positions 1+) should not change when state changes"


def test_neutral_state_produces_valid_output(embeddings, dummy_input_ids, config):
    neutral_state = torch.tensor([0.0, 0.0, 0.0, 0.5, 0.0, 0.2, 0.0, 0.0, 0.0]).unsqueeze(0)
    neutral_state = neutral_state.expand(config["batch_size"], -1)
    output = embeddings(dummy_input_ids, neutral_state)
    assert not torch.isnan(output).any(), "NaN values in output for neutral state"


# ------------------------------------------------------------------
# Padding tests
# ------------------------------------------------------------------

def test_padding_token_embedding_is_zero(embeddings, config):
    # padding_idx=0 means token ID 0 always embeds to zero vector
    pad_ids = torch.zeros(config["batch_size"], config["max_seq_len"], dtype=torch.long)
    state   = torch.rand(config["batch_size"], config["state_dim"])
    embeddings(pad_ids, state)  # forward pass must not raise on all-padding input

    # Token embeddings at padding positions should be zero
    # (positional still adds, but token part is zero)
    token_embeds = embeddings.token_embedding(pad_ids)
    assert torch.allclose(token_embeds, torch.zeros_like(token_embeds)), \
        "Padding token (ID=0) should produce zero token embeddings"


# ------------------------------------------------------------------
# Parameter tests
# ------------------------------------------------------------------

def test_has_learnable_parameters(embeddings):
    total = sum(p.numel() for p in embeddings.parameters())
    assert total > 0, "Embeddings module has no learnable parameters"


def test_parameter_count(embeddings, config):
    # token_embedding: vocab_size * embed_dim
    # positional:      max_seq_len * embed_dim
    # state linear:    state_dim * embed_dim + embed_dim (weight + bias)
    expected = (
        config["vocab_size"] * config["embed_dim"]
        + config["max_seq_len"] * config["embed_dim"]
        + config["state_dim"] * config["embed_dim"] + config["embed_dim"]
    )
    actual = sum(p.numel() for p in embeddings.parameters())
    assert actual == expected, f"Expected {expected} params, got {actual}"
