"""Subword tokenizer for ASR using Byte-Pair Encoding (BPE).

Implements a simple BPE tokenizer that learns merge rules from a text corpus
and encodes/decodes between text and token IDs. Includes special tokens
for CTC blank, start-of-sequence, end-of-sequence, and unknown.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TokenizerConfig:
    """Configuration for the BPE tokenizer.

    Args:
        vocab_size: Target vocabulary size.
        min_frequency: Minimum pair frequency to merge.
        special_tokens: List of special token strings.
        unk_token: Unknown token string.
        blank_token: CTC blank token string.
        bos_token: Beginning-of-sequence token.
        eos_token: End-of-sequence token.
    """

    vocab_size: int = 1000
    min_frequency: int = 2
    special_tokens: list[str] = field(default_factory=lambda: ["<blank>", "<unk>", "<bos>", "<eos>"])
    unk_token: str = "<unk>"
    blank_token: str = "<blank>"
    bos_token: str = "<bos>"
    eos_token: str = "<eos>"


class BPETokenizer:
    """Byte-Pair Encoding tokenizer for speech recognition.

    Learns subword units from text data by iteratively merging the most
    frequent character pairs. Supports encoding text to token IDs and
    decoding back to text.

    Args:
        config: Tokenizer configuration.
    """

    def __init__(self, config: Optional[TokenizerConfig] = None) -> None:
        self.config = config or TokenizerConfig()
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.merges: list[tuple[str, str]] = []
        self._initialize_special_tokens()

    def _initialize_special_tokens(self) -> None:
        """Add special tokens to the vocabulary."""
        for i, token in enumerate(self.config.special_tokens):
            self.token_to_id[token] = i
            self.id_to_token[i] = token

    @property
    def blank_id(self) -> int:
        """Token ID for the CTC blank symbol."""
        return self.token_to_id[self.config.blank_token]

    @property
    def unk_id(self) -> int:
        """Token ID for the unknown symbol."""
        return self.token_to_id[self.config.unk_token]

    @property
    def vocab_size(self) -> int:
        """Current vocabulary size."""
        return len(self.token_to_id)

    def train(self, texts: list[str]) -> None:
        """Learn BPE merge rules from a corpus of text.

        Args:
            texts: List of training text strings.
        """
        word_freqs: Counter[str] = Counter()
        for text in texts:
            words = text.lower().strip().split()
            for word in words:
                word_freqs[" ".join(word) + " </w>"] += 1

        base_chars = set()
        for word in word_freqs:
            for ch in word.split():
                base_chars.add(ch)

        idx = len(self.config.special_tokens)
        for ch in sorted(base_chars):
            if ch not in self.token_to_id:
                self.token_to_id[ch] = idx
                self.id_to_token[idx] = ch
                idx += 1

        while len(self.token_to_id) < self.config.vocab_size:
            pairs = self._get_pair_frequencies(word_freqs)
            if not pairs:
                break

            best_pair = max(pairs, key=pairs.get)
            if pairs[best_pair] < self.config.min_frequency:
                break

            self.merges.append(best_pair)
            merged = best_pair[0] + best_pair[1]
            if merged not in self.token_to_id:
                self.token_to_id[merged] = idx
                self.id_to_token[idx] = merged
                idx += 1

            word_freqs = self._merge_pair(word_freqs, best_pair)

    def _get_pair_frequencies(self, word_freqs: Counter[str]) -> dict[tuple[str, str], int]:
        """Count frequencies of adjacent symbol pairs across the vocabulary.

        Args:
            word_freqs: Mapping from space-separated words to their frequencies.

        Returns:
            Mapping from symbol pairs to their total frequency.
        """
        pairs: dict[tuple[str, str], int] = {}
        for word, freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pairs[pair] = pairs.get(pair, 0) + freq
        return pairs

    def _merge_pair(
        self, word_freqs: Counter[str], pair: tuple[str, str]
    ) -> Counter[str]:
        """Apply a merge operation to all words in the vocabulary.

        Args:
            word_freqs: Current word frequency mapping.
            pair: The symbol pair to merge.

        Returns:
            Updated word frequency mapping.
        """
        new_freqs: Counter[str] = Counter()
        bigram = re.escape(pair[0]) + r"\s+" + re.escape(pair[1])
        replacement = pair[0] + pair[1]

        for word, freq in word_freqs.items():
            new_word = re.sub(bigram, replacement, word)
            new_freqs[new_word] = freq

        return new_freqs

    def encode(self, text: str) -> list[int]:
        """Encode text into a sequence of token IDs.

        Args:
            text: Input text string.

        Returns:
            List of token IDs.
        """
        words = text.lower().strip().split()
        token_ids: list[int] = []

        for word in words:
            symbols = list(word) + ["</w>"]

            for merge_a, merge_b in self.merges:
                i = 0
                new_symbols: list[str] = []
                while i < len(symbols):
                    if i < len(symbols) - 1 and symbols[i] == merge_a and symbols[i + 1] == merge_b:
                        new_symbols.append(merge_a + merge_b)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                symbols = new_symbols

            for sym in symbols:
                token_ids.append(self.token_to_id.get(sym, self.unk_id))

        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        """Decode a sequence of token IDs back to text.

        Args:
            token_ids: List of token IDs.

        Returns:
            Decoded text string.
        """
        tokens = []
        for tid in token_ids:
            token = self.id_to_token.get(tid, self.config.unk_token)
            if token in self.config.special_tokens:
                continue
            tokens.append(token)

        text = "".join(tokens)
        text = text.replace("</w>", " ")
        return text.strip()

    def save(self, path: str) -> None:
        """Save tokenizer vocabulary and merges to a JSON file.

        Args:
            path: Output file path.
        """
        data = {
            "config": {
                "vocab_size": self.config.vocab_size,
                "special_tokens": self.config.special_tokens,
            },
            "token_to_id": self.token_to_id,
            "merges": [list(m) for m in self.merges],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> BPETokenizer:
        """Load a tokenizer from a JSON file.

        Args:
            path: Path to the saved tokenizer file.

        Returns:
            Loaded BPETokenizer instance.
        """
        with open(path) as f:
            data = json.load(f)

        config = TokenizerConfig(
            vocab_size=data["config"]["vocab_size"],
            special_tokens=data["config"]["special_tokens"],
        )
        tokenizer = cls(config)
        tokenizer.token_to_id = data["token_to_id"]
        tokenizer.id_to_token = {int(k): v for k, v in
                                  {v: k for k, v in data["token_to_id"].items()}.items()}
        tokenizer.id_to_token = {v: k for k, v in tokenizer.token_to_id.items()}
        tokenizer.merges = [tuple(m) for m in data["merges"]]
        return tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BPE tokenizer for ASR")
    parser.add_argument("--vocab-size", type=int, default=200, help="Target vocab size")
    parser.add_argument("--text", type=str, default=None, help="Text to encode")
    args = parser.parse_args()

    corpus = [
        "the quick brown fox jumps over the lazy dog",
        "speech recognition converts audio to text",
        "the model learns to predict the next token",
        "automatic speech recognition is a key technology",
        "the encoder processes the audio features",
        "the decoder generates the output text",
        "beam search finds the best hypothesis",
        "the language model rescores the candidates",
    ]

    config = TokenizerConfig(vocab_size=args.vocab_size)
    tokenizer = BPETokenizer(config)
    tokenizer.train(corpus)

    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Merge rules: {len(tokenizer.merges)}")
    print(f"Blank ID: {tokenizer.blank_id}")

    test_text = args.text or "the speech model"
    ids = tokenizer.encode(test_text)
    decoded = tokenizer.decode(ids)
    print(f"\nEncode: '{test_text}' → {ids}")
    print(f"Decode: {ids} → '{decoded}'")
