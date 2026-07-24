"""
Training hyperparameters for DogEmotionModel.
All training, model, and data settings live here.
"""

CONFIG = {
    # --- Model architecture ---
    "vocab_size":    1155,   # from tokenizer/vocab.json
    "embed_dim":     64,
    "num_heads":     4,
    "num_layers":    3,
    "ff_dim":        128,
    "max_seq_len":   32,
    "state_dim":     9,
    "dropout":       0.1,

    # --- Training ---
    "batch_size":       64,
    "learning_rate":    3e-4,
    "weight_decay":     1e-4,
    "epochs":           100,
    "patience":         15,       # early stopping — stop if val loss doesn't improve
    "warmup_steps":     200,      # linear warmup before cosine annealing

    # --- Loss ---
    # Weighted MSE: mouth and eyebrow are most visually impactful
    # Order: mouth, eyebrow, eyelid, pupil, ear, tail, tongue, blush, tilt
    "param_weights": [2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.8],

    # --- Scheduler ---
    "scheduler": "cosine",        # cosine annealing with linear warmup

    # --- Paths ---
    "train_data":   "data/generated/train.json",
    "val_data":     "data/generated/val.json",
    "checkpoint_dir": "checkpoints/",
    "best_model":   "checkpoints/best_model.pt",
    "log_file":     "checkpoints/training_log.json",
}
