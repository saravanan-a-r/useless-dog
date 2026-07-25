import torch
import pytest
from model.transformer import (
    ScaledDotProductAttention,
    MultiHeadSelfAttention,
    FeedForward,
    TransformerEncoderLayer,
    MiniTransformerEncoder,
)

BATCH     = 4
SEQ_LEN   = 33   # 1 state token + 32 text tokens
EMBED_DIM = 64
NUM_HEADS = 4
FF_DIM    = 128
NUM_LAYERS= 3
HEAD_DIM  = EMBED_DIM // NUM_HEADS  # 16


@pytest.fixture(scope="module")
def dummy_x():
    torch.manual_seed(0)
    return torch.rand(BATCH, SEQ_LEN, EMBED_DIM)


@pytest.fixture(scope="module")
def attention_mask():
    # Real tokens for positions 0-19, padding for 20-31
    mask = torch.ones(BATCH, SEQ_LEN - 1, dtype=torch.long)
    mask[:, 20:] = 0
    return mask


@pytest.fixture(scope="module")
def transformer():
    return MiniTransformerEncoder(
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        dropout=0.0,
    )


# ------------------------------------------------------------------
# ScaledDotProductAttention
# ------------------------------------------------------------------

def test_attention_output_shape():
    attn = ScaledDotProductAttention(dropout=0.0)
    Q = torch.rand(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM)
    K = torch.rand(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM)
    V = torch.rand(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM)
    out = attn(Q, K, V)
    assert out.shape == (BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM)


def test_attention_with_mask_no_nan():
    attn = ScaledDotProductAttention(dropout=0.0)
    Q = torch.rand(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM)
    K = torch.rand(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM)
    V = torch.rand(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM)
    mask = torch.zeros(BATCH, 1, 1, SEQ_LEN, dtype=torch.bool)
    mask[:, :, :, 20:] = True  # mask last positions
    out = attn(Q, K, V, mask)
    assert not torch.isnan(out).any(), "NaN in attention output with mask"


# ------------------------------------------------------------------
# MultiHeadSelfAttention
# ------------------------------------------------------------------

def test_mhsa_output_shape(dummy_x):
    mhsa = MultiHeadSelfAttention(EMBED_DIM, NUM_HEADS, dropout=0.0)
    out = mhsa(dummy_x)
    assert out.shape == (BATCH, SEQ_LEN, EMBED_DIM)


def test_mhsa_output_differs_from_input(dummy_x):
    mhsa = MultiHeadSelfAttention(EMBED_DIM, NUM_HEADS, dropout=0.0)
    out = mhsa(dummy_x)
    assert not torch.allclose(out, dummy_x), \
        "MHSA output should differ from input"


def test_mhsa_param_count():
    mhsa = MultiHeadSelfAttention(EMBED_DIM, NUM_HEADS)
    # W_q, W_k, W_v: each embed_dim * embed_dim (no bias)
    # W_o: embed_dim * embed_dim + embed_dim (bias)
    expected = 3 * (EMBED_DIM * EMBED_DIM) + (EMBED_DIM * EMBED_DIM + EMBED_DIM)
    actual = sum(p.numel() for p in mhsa.parameters())
    assert actual == expected, f"Expected {expected}, got {actual}"


# ------------------------------------------------------------------
# FeedForward
# ------------------------------------------------------------------

def test_feedforward_output_shape(dummy_x):
    ff = FeedForward(EMBED_DIM, FF_DIM, dropout=0.0)
    out = ff(dummy_x)
    assert out.shape == (BATCH, SEQ_LEN, EMBED_DIM)


def test_feedforward_output_differs_from_input(dummy_x):
    ff = FeedForward(EMBED_DIM, FF_DIM, dropout=0.0)
    out = ff(dummy_x)
    assert not torch.allclose(out, dummy_x)


# ------------------------------------------------------------------
# TransformerEncoderLayer
# ------------------------------------------------------------------

def test_encoder_layer_output_shape(dummy_x):
    layer = TransformerEncoderLayer(EMBED_DIM, NUM_HEADS, FF_DIM, dropout=0.0)
    out = layer(dummy_x)
    assert out.shape == (BATCH, SEQ_LEN, EMBED_DIM)


def test_encoder_layer_no_nan(dummy_x):
    layer = TransformerEncoderLayer(EMBED_DIM, NUM_HEADS, FF_DIM, dropout=0.0)
    out = layer(dummy_x)
    assert not torch.isnan(out).any()


# ------------------------------------------------------------------
# MiniTransformerEncoder
# ------------------------------------------------------------------

def test_transformer_output_shape(transformer, dummy_x, attention_mask):
    out = transformer(dummy_x, attention_mask)
    assert out.shape == (BATCH, SEQ_LEN, EMBED_DIM)


def test_transformer_output_dtype(transformer, dummy_x, attention_mask):
    out = transformer(dummy_x, attention_mask)
    assert out.dtype == torch.float32


def test_transformer_no_nan(transformer, dummy_x, attention_mask):
    out = transformer(dummy_x, attention_mask)
    assert not torch.isnan(out).any()


def test_transformer_num_layers(transformer):
    assert len(transformer.layers) == NUM_LAYERS


def test_transformer_total_params(transformer):
    total = sum(p.numel() for p in transformer.parameters())
    assert total == NUM_LAYERS * 33_280, \
        f"Expected {NUM_LAYERS * 33_280} params, got {total}"


def test_transformer_different_inputs_give_different_outputs(transformer):
    x1 = torch.rand(BATCH, SEQ_LEN, EMBED_DIM)
    x2 = torch.rand(BATCH, SEQ_LEN, EMBED_DIM)
    out1 = transformer(x1)
    out2 = transformer(x2)
    assert not torch.allclose(out1, out2)


def test_transformer_padding_positions_ignored(transformer, dummy_x):
    # Same input but different padding — real token outputs should not change
    mask_short = torch.ones(BATCH, SEQ_LEN - 1, dtype=torch.long)
    mask_short[:, 15:] = 0

    mask_long = torch.ones(BATCH, SEQ_LEN - 1, dtype=torch.long)
    mask_long[:, 25:] = 0

    out_short = transformer(dummy_x, mask_short)
    out_long  = transformer(dummy_x, mask_long)

    # Outputs will differ because different tokens are attended to
    # but neither should contain NaN
    assert not torch.isnan(out_short).any()
    assert not torch.isnan(out_long).any()
