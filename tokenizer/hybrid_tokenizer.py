"""
HybridTokenizer — combines WordTokenizer and WordPieceTokenizer.

Strategy:
    1. For each word, check word_level tokenizer first
    2. If known → use its ID directly
    3. If unknown ([UNK]) → fall back to WordPiece, offset IDs by word vocab size

Produces a single unified final_vocab.json with zero ID conflicts:
    0   - (word_vocab_size - 1)                → word-level tokens
    word_vocab_size - (word_vocab_size + 1000)  → wordpiece tokens
"""

import json
import os

from .word_tokenizer import WordTokenizer
from .wordpiece_tokenizer import WordPieceTokenizer


class HybridTokenizer:
    """
    Unified tokenizer that merges word-level and WordPiece vocabs into one
    conflict-free ID space and saves to final_vocab.json.

    Input sequence format for the model:
        [START] <tokens> [SEP] [END] [PAD] [PAD] ...

    The previous state (9 floats) is NOT tokenized — passed separately to the model.
    """

    DEFAULT_FINAL_VOCAB_PATH = os.path.join(os.path.dirname(__file__), "vocab.json")

    def __init__(
        self,
        word_tokenizer: WordTokenizer = None,
        wordpiece_tokenizer: WordPieceTokenizer = None,
        max_seq_len: int = 32,
    ):
        self.max_seq_len = max_seq_len
        self.wt = word_tokenizer or WordTokenizer()
        self.wp = wordpiece_tokenizer or WordPieceTokenizer()

        # WordPiece IDs are offset so they never clash with word-level IDs
        self.wp_offset = self.wt.vocab_size()

        # Build the unified vocab
        self.final_vocab: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self._build_final_vocab()

    # ------------------------------------------------------------------
    # Unified vocab
    # ------------------------------------------------------------------

    def _build_final_vocab(self) -> None:
        """
        Merge word-level vocab (as-is) and WordPiece vocab into a single
        conflict-free mapping with continuous IDs.

        - Word-level tokens keep their original IDs (0 to word_vocab_size-1)
        - WordPiece-only tokens are assigned fresh sequential IDs starting
          from word_vocab_size (no gaps, no conflicts)
        """
        # 1. Add all word-level tokens (IDs unchanged)
        for token, idx in self.wt.vocab.items():
            self.final_vocab[token] = idx
            self.id_to_token[idx] = token

        # 2. Add WordPiece-only tokens with fresh sequential IDs
        wp_special = {"[PAD]", "[UNK]", "[START]", "[END]", "[SEP]"}
        next_id = self.wp_offset  # starts right after word vocab
        for token in self.wp.vocab:
            if token in wp_special:
                continue
            if token in self.final_vocab:
                # already covered by word vocab — skip, no gap created
                continue
            self.final_vocab[token] = next_id
            self.id_to_token[next_id] = token
            next_id += 1

    def save_final_vocab(self, path: str = None) -> None:
        """Save the unified vocab to final_vocab.json."""
        path = path or self.DEFAULT_FINAL_VOCAB_PATH
        with open(path, "w") as f:
            json.dump(self.final_vocab, f, indent=2)
        print(f"Final vocab ({len(self.final_vocab)} tokens) saved to {path}")

    def total_vocab_size(self) -> int:
        return len(self.final_vocab)

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def _tokenize_text(self, text: str) -> list[int]:
        """
        Tokenize raw text into a list of unified IDs.
        Word-level first; WordPiece fallback for unknowns.
        """
        # Basic preprocessing: lowercase and split on whitespace
        words = text.lower().strip().split()
        ids = []

        for word in words:
            if self.wt.is_known(word):
                # Known word → use word-level ID directly
                ids.append(self.wt.vocab[word])
            else:
                # Unknown → WordPiece fallback with offset
                wp_tokens = self.wp.encode_word(word)
                for tok in wp_tokens:
                    if tok == "[UNK]":
                        ids.append(self.wt.vocab["[UNK]"])
                    elif tok in self.final_vocab:
                        ids.append(self.final_vocab[tok])
                    else:
                        ids.append(self.wt.vocab["[UNK]"])

        return ids

    def encode(self, raw_text: str) -> dict:
        """
        Encode raw text into padded token IDs for the model.

        Returns:
            {
                "input_ids":      list[int],  # padded to max_seq_len
                "attention_mask": list[int],  # 1 = real token, 0 = padding
                "token_count":    int         # number of non-pad tokens
            }

        Sequence format:
            [START] <content tokens> [SEP] [END] [PAD] [PAD] ...
        """
        start_id = self.wt.vocab["[START]"]
        end_id   = self.wt.vocab["[END]"]
        sep_id   = self.wt.vocab["[SEP]"]
        pad_id   = self.wt.vocab["[PAD]"]

        content_ids = self._tokenize_text(raw_text)

        # Build sequence: [START] content [SEP] [END]
        # Reserve 3 slots for [START], [SEP], [END]
        max_content = self.max_seq_len - 3
        content_ids = content_ids[:max_content]  # truncate if too long

        sequence = [start_id] + content_ids + [sep_id, end_id]
        token_count = len(sequence)

        # Pad to max_seq_len
        padding = [pad_id] * (self.max_seq_len - token_count)
        input_ids = sequence + padding
        attention_mask = [1] * token_count + [0] * len(padding)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_count": token_count,
        }

    def decode(self, ids: list[int]) -> list[str]:
        """Convert unified IDs back to tokens."""
        return [self.id_to_token.get(i, "[UNK]") for i in ids]
