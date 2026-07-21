"""
TextPreprocessor — normalizes raw user input before tokenization.

Pipeline (in order):
    1. Lowercase
    2. Expand contractions      ("don't" → "do not")
    3. Strip punctuation        (keep apostrophes mid-word for contractions)
    4. Normalize whitespace
    5. Synonym mapping          ("furious" → "angry", "doggo" → "dog")
    6. Remove stop words        (keep emotion/action bearing words)
"""

import json
import os
import re


class TextPreprocessor:

    # Words to remove — carry no emotion or action meaning
    STOP_WORDS = {
        "the", "a", "an", "please", "can", "you", "i", "want",
        "to", "my", "your", "its", "this", "that", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "will", "would", "could", "should",
        "may", "might", "shall", "of", "in", "on", "at", "for",
        "with", "about", "into", "from", "by", "as", "up", "or",
        "if", "then", "when", "where", "how", "what", "which",
        "am", "us", "him", "her", "them", "we", "they", "he", "she",
        "me", "it",
    }

    # Words to always KEEP even if they look like stop words
    KEEP_WORDS = {
        "not", "more", "less", "very", "slightly", "now", "also",
        "but", "and", "too", "no", "never", "stop", "reset",
    }

    def __init__(
        self,
        contractions_path: str = None,
        synonym_map_path: str = None,
    ):
        base = os.path.dirname(__file__)
        contractions_path = contractions_path or os.path.join(base, "contractions.json")
        synonym_map_path  = synonym_map_path  or os.path.join(base, "synonym_map.json")

        with open(contractions_path) as f:
            self.contractions: dict[str, str] = json.load(f)

        with open(synonym_map_path) as f:
            raw = json.load(f)

        # Flatten all synonym categories into one lookup dict
        self.synonym_map: dict[str, str] = {}
        for category in raw.values():
            self.synonym_map.update(category)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def preprocess(self, text: str) -> list[str]:
        """
        Normalize raw user input and return a list of clean word tokens.

        Example:
            "Don't make the doggo FURIOUS please!"
            → ["not", "make", "dog", "angry"]
        """
        text = self._lowercase(text)
        text = self._expand_contractions(text)
        text = self._strip_punctuation(text)
        text = self._normalize_whitespace(text)
        words = text.split()
        words = self._apply_synonyms(words)
        words = self._remove_stop_words(words)
        return words

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def _lowercase(self, text: str) -> str:
        return text.lower()

    def _expand_contractions(self, text: str) -> str:
        # Sort by length descending so longer contractions match first
        for contraction, expanded in sorted(self.contractions.items(), key=lambda x: -len(x[0])):
            text = text.replace(contraction, expanded)
        return text

    def _strip_punctuation(self, text: str) -> str:
        # Remove all punctuation except apostrophes inside words (e.g. "it's" mid-word)
        # First remove apostrophes that are NOT between letters (e.g. trailing ')
        text = re.sub(r"(?<![a-z])'|'(?![a-z])", " ", text)
        # Remove all remaining non-alphanumeric characters except spaces and apostrophes
        text = re.sub(r"[^a-z0-9\s']", " ", text)
        # Remove leftover apostrophes that weren't part of contractions
        text = text.replace("'", "")
        return text

    def _normalize_whitespace(self, text: str) -> str:
        return " ".join(text.split())

    def _apply_synonyms(self, words: list[str]) -> list[str]:
        return [self.synonym_map.get(word, word) for word in words]

    def _remove_stop_words(self, words: list[str]) -> list[str]:
        return [
            word for word in words
            if word in self.KEEP_WORDS or word not in self.STOP_WORDS
        ]
