"""
WordPiece tokenizer trained from scratch on a domain corpus.
Used as a fallback when the word-level tokenizer returns [UNK].

Vocab is saved to / loaded from wordpiece_vocab.json.
"""

import json
import os
from collections import defaultdict


class WordPieceTokenizer:
    """
    WordPiece tokenizer trained on the domain corpus.

    Training:
        1. Start with character-level vocab (a-z, ##a-##z, digits)
        2. Repeatedly merge the pair with the highest score:
               score = freq(AB) / (freq(A) * freq(B))
        3. Stop when vocab reaches target size

    Encoding (greedy longest-match):
        "wagging" → ["wag", "##g", "##ing"]
    """

    DEFAULT_VOCAB_PATH = os.path.join(os.path.dirname(__file__), "wordpiece_vocab.json")

    # Special tokens shared with word tokenizer (must keep same IDs if combined later)
    SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[START]", "[END]", "[SEP]"]

    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self.vocab: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, vocab_path: str = None) -> None:
        path = vocab_path or self.DEFAULT_VOCAB_PATH
        with open(path, "w") as f:
            json.dump(self.vocab, f, indent=2)
        print(f"WordPiece vocab ({len(self.vocab)} tokens) saved to {path}")

    def load(self, vocab_path: str = None) -> None:
        path = vocab_path or self.DEFAULT_VOCAB_PATH
        with open(path, "r") as f:
            self.vocab = json.load(f)
        self.id_to_token = {idx: token for token, idx in self.vocab.items()}
        print(f"WordPiece vocab loaded: {len(self.vocab)} tokens from {path}")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, corpus: list[str]) -> None:
        """
        Train WordPiece vocabulary from a list of words.

        Steps:
            1. Initialize vocab with special tokens + all characters + ##characters
            2. Represent each word as a list of current subword units
            3. Count all adjacent pair frequencies
            4. Score each pair: freq(AB) / (freq(A) * freq(B))
            5. Merge highest-scoring pair → add to vocab
            6. Repeat until vocab_size reached
        """
        print(f"Training WordPiece on {len(corpus)} words, target vocab size: {self.vocab_size}")

        # Step 1: Initialize vocab with special tokens + characters
        self.vocab = {}
        idx = 0
        for tok in self.SPECIAL_TOKENS:
            self.vocab[tok] = idx
            idx += 1

        # Add all characters seen in corpus
        chars = set()
        for word in corpus:
            for i, ch in enumerate(word):
                chars.add(ch if i == 0 else "##" + ch)
        for ch in sorted(chars):
            if ch not in self.vocab:
                self.vocab[ch] = idx
                idx += 1

        # Step 2: Represent each word as list of subword units (char level)
        # word_splits: list of (subword_list, word_freq)
        word_freq: dict[str, int] = defaultdict(int)
        for word in corpus:
            word_freq[word] += 1

        # Convert each word to initial character-level splits
        splits: dict[str, list[str]] = {}
        for word in word_freq:
            split = [word[0]] + ["##" + c for c in word[1:]]
            splits[word] = split

        # Step 3-6: Iterative merging
        while len(self.vocab) < self.vocab_size:
            # Count pair frequencies
            pair_freq: dict[tuple, int] = defaultdict(int)
            unit_freq: dict[str, int] = defaultdict(int)

            for word, freq in word_freq.items():
                units = splits[word]
                for unit in units:
                    unit_freq[unit] += freq
                for i in range(len(units) - 1):
                    pair_freq[(units[i], units[i + 1])] += freq

            if not pair_freq:
                break

            # Score each pair
            best_pair = None
            best_score = -1
            for pair, freq in pair_freq.items():
                a, b = pair
                score = freq / (unit_freq[a] * unit_freq[b])
                if score > best_score:
                    best_score = score
                    best_pair = pair

            if best_pair is None:
                break

            # Merge best pair into new token
            a, b = best_pair
            # New token: if b starts with ##, strip ## prefix for merge
            new_token = a + b[2:] if b.startswith("##") else a + b

            self.vocab[new_token] = idx
            idx += 1

            # Update all splits: replace occurrences of (a, b) with new_token
            for word in word_freq:
                units = splits[word]
                new_units = []
                i = 0
                while i < len(units):
                    if i < len(units) - 1 and units[i] == a and units[i + 1] == b:
                        new_units.append(new_token)
                        i += 2
                    else:
                        new_units.append(units[i])
                        i += 1
                splits[word] = new_units

            if len(self.vocab) % 100 == 0:
                print(f"  vocab size: {len(self.vocab)}")

        self.id_to_token = {v: k for k, v in self.vocab.items()}
        print(f"Training complete. Final vocab size: {len(self.vocab)}")

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode_word(self, word: str) -> list[str]:
        """
        Encode a single word into subword tokens using greedy longest-match.

        Example:
            "wagging" → ["wag", "##g", "##ing"]
        """
        if word in self.vocab:
            return [word]

        tokens = []
        remaining = word
        is_start = True

        while remaining:
            found = False
            # Try longest prefix first
            for end in range(len(remaining), 0, -1):
                prefix = remaining[:end] if is_start else "##" + remaining[:end]
                if prefix in self.vocab:
                    tokens.append(prefix)
                    remaining = remaining[end:]
                    is_start = False
                    found = True
                    break

            if not found:
                # Even single char not in vocab → [UNK]
                return ["[UNK]"]

        return tokens

    def encode(self, word: str) -> list[int]:
        """Encode a single word to a list of subword IDs."""
        unk_id = self.vocab.get("[UNK]", 1)
        return [self.vocab.get(tok, unk_id) for tok in self.encode_word(word)]

    def decode(self, ids: list[int]) -> str:
        """Decode subword IDs back to a word string."""
        tokens = [self.id_to_token.get(i, "[UNK]") for i in ids]
        word = ""
        for tok in tokens:
            if tok.startswith("##"):
                word += tok[2:]
            else:
                word += tok
        return word

    def vocab_size_actual(self) -> int:
        return len(self.vocab)
