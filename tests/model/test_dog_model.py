import torch
import pytest
import os
import tempfile
from model.dog_model import DogEmotionModel
from model.regression_head import PARAM_NAMES, ZERO_ONE_PARAMS

BATCH       = 4
SEQ_LEN     = 32
VOCAB_SIZE  = 1155
STATE_DIM   = 9


@pytest.fixture(scope="module")
def model():
    return DogEmotionModel(dropout=0.0)


@pytest.fixture(scope="module")
def dummy_inputs():
    torch.manual_seed(42)
    input_ids      = torch.randint(1, VOCAB_SIZE, (BATCH, SEQ_LEN))
    attention_mask = torch.ones(BATCH, SEQ_LEN, dtype=torch.long)
    attention_mask[:, 20:] = 0
    previous_state = torch.rand(BATCH, STATE_DIM)
    return input_ids, attention_mask, previous_state


# ------------------------------------------------------------------
# Forward pass shape and type
# ------------------------------------------------------------------

def test_output_shape(model, dummy_inputs):
    out = model(*dummy_inputs)
    assert out.shape == (BATCH, STATE_DIM)


def test_output_dtype_float32(model, dummy_inputs):
    out = model(*dummy_inputs)
    assert out.dtype == torch.float32


def test_no_nan_in_output(model, dummy_inputs):
    out = model(*dummy_inputs)
    assert not torch.isnan(out).any()


# ------------------------------------------------------------------
# Output value ranges
# ------------------------------------------------------------------

def test_all_outputs_within_minus1_to_1(model, dummy_inputs):
    out = model(*dummy_inputs)
    assert (out >= -1.0).all() and (out <= 1.0).all()


def test_zero_one_params_non_negative(model, dummy_inputs):
    out = model(*dummy_inputs)
    assert (out[:, ZERO_ONE_PARAMS] >= 0).all()


# ------------------------------------------------------------------
# Stateful behaviour — previous state changes output
# ------------------------------------------------------------------

def test_different_states_give_different_outputs(model, dummy_inputs):
    input_ids, attention_mask, _ = dummy_inputs
    state_neutral = torch.zeros(BATCH, STATE_DIM)
    state_happy   = torch.ones(BATCH, STATE_DIM)

    out_neutral = model(input_ids, attention_mask, state_neutral)
    out_happy   = model(input_ids, attention_mask, state_happy)

    assert not torch.allclose(out_neutral, out_happy), \
        "Different previous states should produce different outputs"


def test_same_inputs_give_same_outputs(model, dummy_inputs):
    out1 = model(*dummy_inputs)
    out2 = model(*dummy_inputs)
    assert torch.allclose(out1, out2), \
        "Same inputs should always give same outputs"


# ------------------------------------------------------------------
# Param count
# ------------------------------------------------------------------

def test_total_param_count(model):
    counts = model.param_count()
    assert counts["total"] == counts["embeddings"] + counts["transformer"] + counts["regression_head"]


def test_model_under_200k_params(model):
    total = model.param_count()["total"]
    assert total < 200_000, f"Model has {total:,} params — expected under 200K"


# ------------------------------------------------------------------
# predict() — named dict output
# ------------------------------------------------------------------

def test_predict_returns_all_param_names(model):
    input_ids      = torch.randint(1, VOCAB_SIZE, (1, SEQ_LEN))
    attention_mask = torch.ones(1, SEQ_LEN, dtype=torch.long)
    previous_state = torch.zeros(1, STATE_DIM)
    result = model.predict(input_ids, attention_mask, previous_state)
    assert set(result.keys()) == set(PARAM_NAMES)


def test_predict_values_in_correct_range(model):
    input_ids      = torch.randint(1, VOCAB_SIZE, (1, SEQ_LEN))
    attention_mask = torch.ones(1, SEQ_LEN, dtype=torch.long)
    previous_state = torch.zeros(1, STATE_DIM)
    result = model.predict(input_ids, attention_mask, previous_state)
    for name, val in result.items():
        assert -1.0 <= val <= 1.0, f"{name}={val} is outside [-1, 1]"


# ------------------------------------------------------------------
# Save and load checkpoint
# ------------------------------------------------------------------

def test_save_and_load_produces_same_output(model, dummy_inputs):
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.pt")
        model.save(path)

        loaded = DogEmotionModel.load(path)
        loaded.eval()

        out_original = model(*dummy_inputs)
        out_loaded   = loaded(*dummy_inputs)

        assert torch.allclose(out_original, out_loaded, atol=1e-5), \
            "Loaded model produces different output than original"


def test_saved_checkpoint_contains_config(model):
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.pt")
        model.save(path)
        checkpoint = torch.load(path, map_location="cpu")
        assert "config" in checkpoint
        assert "state_dict" in checkpoint
        assert checkpoint["config"]["embed_dim"] == 64
        assert checkpoint["config"]["num_layers"] == 3


# ------------------------------------------------------------------
# ONNX export
# ------------------------------------------------------------------

def test_onnx_export_creates_file(model):
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.onnx")
        model.export_onnx(path)
        assert os.path.exists(path), "ONNX file was not created"
        assert os.path.getsize(path) > 0, "ONNX file is empty"
