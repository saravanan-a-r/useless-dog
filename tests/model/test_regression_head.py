import torch
import pytest
from model.regression_head import RegressionHead, PARAM_NAMES, ZERO_ONE_PARAMS

BATCH     = 4
SEQ_LEN   = 33
EMBED_DIM = 64
NUM_PARAMS = 9


@pytest.fixture(scope="module")
def head():
    return RegressionHead(embed_dim=EMBED_DIM, hidden_dim=32, num_params=NUM_PARAMS, dropout=0.0)


@pytest.fixture(scope="module")
def dummy_transformer_out():
    torch.manual_seed(0)
    return torch.rand(BATCH, SEQ_LEN, EMBED_DIM)


# ------------------------------------------------------------------
# Shape tests
# ------------------------------------------------------------------

def test_output_shape(head, dummy_transformer_out):
    out = head(dummy_transformer_out)
    assert out.shape == (BATCH, NUM_PARAMS), \
        f"Expected ({BATCH}, {NUM_PARAMS}), got {out.shape}"


def test_output_dtype_float32(head, dummy_transformer_out):
    out = head(dummy_transformer_out)
    assert out.dtype == torch.float32


# ------------------------------------------------------------------
# Range tests
# ------------------------------------------------------------------

def test_all_values_within_minus1_to_1(head, dummy_transformer_out):
    out = head(dummy_transformer_out)
    assert (out >= -1.0).all() and (out <= 1.0).all(), \
        f"Values outside [-1, 1]: min={out.min().item():.4f}, max={out.max().item():.4f}"


def test_zero_one_params_are_non_negative(head, dummy_transformer_out):
    out = head(dummy_transformer_out)
    zero_one_out = out[:, ZERO_ONE_PARAMS]
    assert (zero_one_out >= 0).all(), \
        f"[0,1] params have negative values: {zero_one_out.min().item():.4f}"


def test_zero_one_params_within_0_to_1(head, dummy_transformer_out):
    out = head(dummy_transformer_out)
    zero_one_out = out[:, ZERO_ONE_PARAMS]
    assert (zero_one_out >= 0).all() and (zero_one_out <= 1).all(), \
        "[0,1] params outside [0, 1] range"


def test_signed_params_can_be_negative(head):
    # Run many random inputs — signed params should sometimes go negative
    torch.manual_seed(99)
    signed_indices = [i for i in range(NUM_PARAMS) if i not in ZERO_ONE_PARAMS]
    found_negative = False
    for _ in range(20):
        x = torch.randn(BATCH, SEQ_LEN, EMBED_DIM)
        out = head(x)
        if (out[:, signed_indices] < 0).any():
            found_negative = True
            break
    assert found_negative, "Signed params never went negative — check tanh/rescaling"


# ------------------------------------------------------------------
# Correct parameter indices
# ------------------------------------------------------------------

@pytest.mark.parametrize("idx,name", list(enumerate(PARAM_NAMES)))
def test_param_names_order(idx, name):
    assert PARAM_NAMES[idx] == name


def test_zero_one_param_indices():
    # eyelid=2, pupil=3, tail=5, tongue=6, blush=7
    assert set(ZERO_ONE_PARAMS) == {2, 3, 5, 6, 7}


# ------------------------------------------------------------------
# to_named_dict
# ------------------------------------------------------------------

def test_to_named_dict_returns_all_keys(head, dummy_transformer_out):
    out = head(dummy_transformer_out)
    named = head.to_named_dict(out[0])
    assert set(named.keys()) == set(PARAM_NAMES)


def test_to_named_dict_values_match_tensor(head, dummy_transformer_out):
    out = head(dummy_transformer_out)
    named = head.to_named_dict(out[0])
    for i, name in enumerate(PARAM_NAMES):
        assert abs(named[name] - out[0][i].item()) < 1e-3


# ------------------------------------------------------------------
# No NaN
# ------------------------------------------------------------------

def test_no_nan_in_output(head, dummy_transformer_out):
    out = head(dummy_transformer_out)
    assert not torch.isnan(out).any()


def test_no_nan_with_zero_input(head):
    x = torch.zeros(BATCH, SEQ_LEN, EMBED_DIM)
    out = head(x)
    assert not torch.isnan(out).any()
