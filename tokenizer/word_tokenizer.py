"""
Word-level tokenizer. Vocabulary is loaded from / saved to vocab.json.
The .py file contains only logic; vocab.json is the source of truth for token-to-ID mappings.
"""

import json
import os


class WordTokenizer:
    """
    Primary tokenizer using a fixed domain vocabulary.

    Special tokens:
        [PAD]   = 0  Padding for batch alignment
        [UNK]   = 1  Unknown words (rare with good synonym map)
        [START] = 2  Start of sequence
        [END]   = 3  End of sequence
        [SEP]   = 4  Separates previous state from current command
    """

    DEFAULT_VOCAB_PATH = os.path.join(os.path.dirname(__file__), "word_level.json")

    def __init__(self, vocab_path: str = None):
        self.vocab: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.load(vocab_path or self.DEFAULT_VOCAB_PATH)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load(self, vocab_path: str) -> None:
        """Load vocab from a JSON file. Keys are tokens, values are integer IDs."""
        with open(vocab_path, "r") as f:
            self.vocab = json.load(f)
        self.id_to_token = {idx: token for token, idx in self.vocab.items()}

    def save(self, vocab_path: str) -> None:
        """Save current vocab to a JSON file."""
        with open(vocab_path, "w") as f:
            json.dump(self.vocab, f, indent=2)

    # ------------------------------------------------------------------
    # Vocab extension (optional — used after dataset generation)
    # ------------------------------------------------------------------

    def build_vocab(self, corpus: list[list[str]]) -> None:
        """
        Extend vocab from a preprocessed training corpus.
        Adds words appearing 2+ times that are not already in the vocab.
        Call save() afterwards to persist the updated vocab.
        """
        freq: dict[str, int] = {}
        for tokens in corpus:
            for token in tokens:
                freq[token] = freq.get(token, 0) + 1

        next_id = len(self.vocab)
        for word, count in freq.items():
            if count >= 2 and word not in self.vocab:
                self.vocab[word] = next_id
                self.id_to_token[next_id] = word
                next_id += 1

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def encode(self, tokens: list[str]) -> list[int]:
        """Convert word tokens to integer IDs. Unknown words get [UNK] = 1."""
        unk_id = self.vocab["[UNK]"]
        return [self.vocab.get(token, unk_id) for token in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        """Convert IDs back to tokens."""
        return [self.id_to_token.get(i, "[UNK]") for i in ids]

    def vocab_size(self) -> int:
        return len(self.vocab)

    def is_known(self, token: str) -> bool:
        """Returns True if token is in vocabulary (excluding [UNK])."""
        return token in self.vocab and token != "[UNK]"
