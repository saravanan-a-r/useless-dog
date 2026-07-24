"""
Trainer for DogEmotionModel.

Steps:
    1. Load train/val datasets from JSON
    2. Tokenize text via HybridTokenizer
    3. Train with weighted MSE loss
    4. Validate each epoch, save best model
    5. Early stopping if val loss stagnates
    6. Log loss curves to JSON for later plotting
"""

import json
import os
import math
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model.dog_model import DogEmotionModel
from tokenizer.word_tokenizer import WordTokenizer
from tokenizer.wordpiece_tokenizer import WordPieceTokenizer
from tokenizer.hybrid_tokenizer import HybridTokenizer
from preprocessor.preprocessor import TextPreprocessor
from training.config import CONFIG


# ------------------------------------------------------------------
# Dataset
# ------------------------------------------------------------------

class DogDataset(Dataset):
    """
    Loads samples from a JSON file.
    Tokenizes input_text and converts previous_state + target_params to tensors.
    """

    def __init__(self, json_path: str, tokenizer: HybridTokenizer, preprocessor: TextPreprocessor):
        with open(json_path) as f:
            self.samples = json.load(f)
        self.tokenizer   = tokenizer
        self.preprocessor = preprocessor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Preprocess + tokenize text
        words  = self.preprocessor.preprocess(sample["input_text"])
        text   = " ".join(words) if words else "neutral"
        encoded = self.tokenizer.encode(text)

        input_ids      = torch.tensor(encoded["input_ids"],      dtype=torch.long)
        attention_mask = torch.tensor(encoded["attention_mask"],  dtype=torch.long)
        previous_state = torch.tensor(sample["previous_state"],   dtype=torch.float32)
        target_params  = torch.tensor(sample["target_params"],    dtype=torch.float32)

        return input_ids, attention_mask, previous_state, target_params


# ------------------------------------------------------------------
# Weighted MSE Loss
# ------------------------------------------------------------------

class WeightedMSELoss(nn.Module):
    """
    MSE loss with per-parameter weights.
    Parameters with higher weight contribute more to the loss.

    weights shape: (9,)
    pred, target shape: (batch, 9)
    """

    def __init__(self, weights: list):
        super().__init__()
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        squared_errors = (pred - target) ** 2           # (batch, 9)
        weighted       = squared_errors * self.weights  # (batch, 9)
        return weighted.mean()


# ------------------------------------------------------------------
# Scheduler with linear warmup + cosine annealing
# ------------------------------------------------------------------

def get_scheduler(optimizer, warmup_steps: int, total_steps: int):
    """
    Linear warmup for warmup_steps, then cosine annealing to 0.
    """
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ------------------------------------------------------------------
# Trainer
# ------------------------------------------------------------------

class Trainer:

    def __init__(self, config: dict = None):
        self.config = config or CONFIG
        self._setup()

    def _setup(self):
        # Tokenizer + preprocessor
        wt = WordTokenizer()
        wp = WordPieceTokenizer()
        wp.load()
        self.tokenizer   = HybridTokenizer(wt, wp, max_seq_len=self.config["max_seq_len"])
        self.preprocessor = TextPreprocessor()

        # Model
        self.model = DogEmotionModel(
            vocab_size  = self.config["vocab_size"],
            embed_dim   = self.config["embed_dim"],
            num_heads   = self.config["num_heads"],
            num_layers  = self.config["num_layers"],
            ff_dim      = self.config["ff_dim"],
            max_seq_len = self.config["max_seq_len"],
            state_dim   = self.config["state_dim"],
            dropout     = self.config["dropout"],
        )

        # Loss
        self.criterion = WeightedMSELoss(self.config["param_weights"])

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr           = self.config["learning_rate"],
            weight_decay = self.config["weight_decay"],
        )

        # Checkpoint dir
        os.makedirs(self.config["checkpoint_dir"], exist_ok=True)

        print(f"Model parameters : {self.model.param_count()['total']:,}")
        print(f"Train data       : {self.config['train_data']}")
        print(f"Val data         : {self.config['val_data']}")

    def _make_loader(self, path: str, shuffle: bool) -> DataLoader:
        dataset = DogDataset(path, self.tokenizer, self.preprocessor)
        return DataLoader(
            dataset,
            batch_size  = self.config["batch_size"],
            shuffle     = shuffle,
            num_workers = 0,
        )

    def _run_epoch(self, loader: DataLoader, train: bool) -> float:
        self.model.train(train)
        total_loss = 0.0

        with torch.set_grad_enabled(train):
            for input_ids, attention_mask, previous_state, target_params in loader:
                pred = self.model(input_ids, attention_mask, previous_state)
                loss = self.criterion(pred, target_params)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    # Gradient clipping — prevents exploding gradients
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    self.scheduler.step()

                total_loss += loss.item()

        return total_loss / len(loader)

    def train(self):
        train_loader = self._make_loader(self.config["train_data"], shuffle=True)
        val_loader   = self._make_loader(self.config["val_data"],   shuffle=False)

        total_steps = len(train_loader) * self.config["epochs"]
        self.scheduler = get_scheduler(
            self.optimizer,
            warmup_steps = self.config["warmup_steps"],
            total_steps  = total_steps,
        )

        best_val_loss  = float("inf")
        patience_count = 0
        log = {"train_loss": [], "val_loss": [], "best_epoch": 0}

        print(f"\nTraining for up to {self.config['epochs']} epochs "
              f"(early stop patience={self.config['patience']})\n")
        print(f"{'Epoch':<8} {'Train Loss':<14} {'Val Loss':<14} {'Best':<6} {'Time'}")
        print("-" * 55)

        for epoch in range(1, self.config["epochs"] + 1):
            t0 = time.time()

            train_loss = self._run_epoch(train_loader, train=True)
            val_loss   = self._run_epoch(val_loader,   train=False)

            elapsed = time.time() - t0
            log["train_loss"].append(round(train_loss, 6))
            log["val_loss"].append(round(val_loss, 6))

            is_best = val_loss < best_val_loss
            marker  = "✓" if is_best else ""

            print(f"{epoch:<8} {train_loss:<14.6f} {val_loss:<14.6f} {marker:<6} {elapsed:.1f}s")

            if is_best:
                best_val_loss      = val_loss
                patience_count     = 0
                log["best_epoch"]  = epoch
                self.model.save(self.config["best_model"])
            else:
                patience_count += 1
                if patience_count >= self.config["patience"]:
                    print(f"\nEarly stopping at epoch {epoch} "
                          f"(no improvement for {self.config['patience']} epochs)")
                    break

        # Save training log
        with open(self.config["log_file"], "w") as f:
            json.dump(log, f, indent=2)

        print(f"\nBest val loss : {best_val_loss:.6f} at epoch {log['best_epoch']}")
        print(f"Model saved   : {self.config['best_model']}")
        print(f"Training log  : {self.config['log_file']}")

        return log


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    trainer = Trainer()
    trainer.train()
