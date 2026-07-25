import pytest
import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from model.positional_encoding import LearnedPositionalEmbedding
from model.embeddings import DogModelEmbeddings


@pytest.fixture(scope="session")
def config():
    return {
        "vocab_size":   1155,
        "embed_dim":    64,
        "max_seq_len":  32,
        "state_dim":    9,
        "batch_size":   4,
        "dropout":      0.0,  # 0.0 for deterministic tests
    }


@pytest.fixture(scope="session")
def pos_enc(config):
    return LearnedPositionalEmbedding(
        max_seq_len=config["max_seq_len"],
        embed_dim=config["embed_dim"],
    )


@pytest.fixture(scope="session")
def embeddings(config):
    return DogModelEmbeddings(
        vocab_size=config["vocab_size"],
        embed_dim=config["embed_dim"],
        max_seq_len=config["max_seq_len"],
        state_dim=config["state_dim"],
        dropout=config["dropout"],
    )


@pytest.fixture(scope="session")
def dummy_input_ids(config):
    torch.manual_seed(42)
    return torch.randint(1, config["vocab_size"], (config["batch_size"], config["max_seq_len"]))


@pytest.fixture(scope="session")
def dummy_state(config):
    torch.manual_seed(42)
    return torch.rand(config["batch_size"], config["state_dim"])
