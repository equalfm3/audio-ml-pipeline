"""Beam search decoding with CTC prefix scoring and language model fusion.

Implements beam search for ASR that combines CTC scores with attention
decoder scores and an optional n-gram language model for rescoring.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class BeamHypothesis:
    """A single hypothesis in the beam search.

    Args:
        tokens: Sequence of decoded token IDs.
        score: Log probability score.
        ctc_score: CTC prefix score component.
        lm_score: Language model score component.
        decoder_state: Cached decoder hidden state.
    """

    tokens: list[int] = field(default_factory=list)
    score: float = 0.0
    ctc_score: float = 0.0
    lm_score: float = 0.0
    decoder_state: Optional[torch.Tensor] = None


@dataclass
class BeamSearchConfig:
    """Configuration for beam search decoding.

    Args:
        beam_width: Number of hypotheses to keep at each step.
        max_len: Maximum output sequence length.
        ctc_weight: Weight for CTC prefix scores.
        lm_weight: Weight for language model scores.
        length_penalty: Penalty factor for hypothesis length.
        eos_id: End-of-sequence token ID.
        blank_id: CTC blank token ID.
    """

    beam_width: int = 10
    max_len: int = 150
    ctc_weight: float = 0.3
    lm_weight: float = 0.1
    length_penalty: float = 0.6
    eos_id: int = 3
    blank_id: int = 0


class NgramLanguageModel:
    """Simple n-gram language model for beam search rescoring.

    Stores n-gram counts and computes log probabilities with
    Kneser-Ney-style backoff smoothing.

    Args:
        order: N-gram order (e.g., 3 for trigram).
        discount: Absolute discount factor.
    """

    def __init__(self, order: int = 3, discount: float = 0.75) -> None:
        self.order = order
        self.discount = discount
        self.ngram_counts: dict[tuple[int, ...], dict[int, int]] = {}
        self.context_totals: dict[tuple[int, ...], int] = {}

    def train(self, sequences: list[list[int]]) -> None:
        """Train the language model on token sequences.

        Args:
            sequences: List of token ID sequences.
        """
        for seq in sequences:
            for n in range(1, self.order + 1):
                for i in range(len(seq) - n + 1):
                    context = tuple(seq[i : i + n - 1]) if n > 1 else ()
                    token = seq[i + n - 1]
                    if context not in self.ngram_counts:
                        self.ngram_counts[context] = {}
                        self.context_totals[context] = 0
                    self.ngram_counts[context][token] = (
                        self.ngram_counts[context].get(token, 0) + 1
                    )
                    self.context_totals[context] += 1

    def score(self, context: list[int], token: int) -> float:
        """Compute log probability of a token given context.

        Uses backoff smoothing: if the full context is not found,
        backs off to shorter contexts.

        Args:
            context: List of preceding token IDs.
            token: Token to score.

        Returns:
            Log probability of the token.
        """
        for n in range(min(len(context), self.order - 1), -1, -1):
            ctx = tuple(context[-n:]) if n > 0 else ()
            if ctx in self.ngram_counts and token in self.ngram_counts[ctx]:
                count = self.ngram_counts[ctx][token]
                total = self.context_totals[ctx]
                prob = max(count - self.discount, 0) / total
                backoff_mass = (self.discount * len(self.ngram_counts[ctx])) / total
                prob += backoff_mass / 1000
                return float(np.log(max(prob, 1e-10)))

        return float(np.log(1e-6))


def ctc_prefix_score(
    log_probs: np.ndarray,
    prefix: list[int],
    blank_id: int = 0,
) -> float:
    """Compute CTC prefix score using forward algorithm.

    Calculates the log probability that the CTC output begins with
    the given prefix, marginalizing over all valid alignments.

    Args:
        log_probs: CTC log probabilities of shape (time, vocab_size).
        prefix: Token ID prefix to score.
        blank_id: CTC blank token ID.

    Returns:
        Log probability of the prefix.
    """
    T = log_probs.shape[0]
    L = len(prefix)

    if L == 0:
        score = 0.0
        for t in range(T):
            score += log_probs[t, blank_id]
        return score

    log_alpha_b = np.full((T, L + 1), -np.inf)
    log_alpha_nb = np.full((T, L + 1), -np.inf)

    log_alpha_b[0, 0] = log_probs[0, blank_id]
    if L > 0:
        log_alpha_nb[0, 1] = log_probs[0, prefix[0]]

    for t in range(1, T):
        for s in range(L + 1):
            log_alpha_b[t, s] = np.logaddexp(
                log_alpha_b[t - 1, s], log_alpha_nb[t - 1, s]
            ) + log_probs[t, blank_id]

            if s > 0:
                token = prefix[s - 1]
                if s >= 2 and prefix[s - 1] == prefix[s - 2]:
                    log_alpha_nb[t, s] = (
                        log_alpha_nb[t - 1, s] + log_probs[t, token]
                    )
                    log_alpha_nb[t, s] = np.logaddexp(
                        log_alpha_nb[t, s],
                        log_alpha_b[t - 1, s - 1] + log_probs[t, token],
                    )
                else:
                    log_alpha_nb[t, s] = np.logaddexp(
                        log_alpha_b[t - 1, s - 1],
                        log_alpha_nb[t - 1, s - 1],
                    )
                    log_alpha_nb[t, s] = np.logaddexp(
                        log_alpha_nb[t, s],
                        log_alpha_nb[t - 1, s],
                    )
                    log_alpha_nb[t, s] += log_probs[t, token]

    return float(np.logaddexp(log_alpha_b[T - 1, L], log_alpha_nb[T - 1, L]))


def beam_search_decode(
    log_probs: np.ndarray,
    config: Optional[BeamSearchConfig] = None,
    lm: Optional[NgramLanguageModel] = None,
) -> list[BeamHypothesis]:
    """Perform beam search decoding on CTC log probabilities.

    Combines CTC prefix scores with optional language model rescoring
    to find the most likely output sequences.

    Args:
        log_probs: CTC log probabilities of shape (time, vocab_size).
        config: Beam search configuration.
        lm: Optional language model for rescoring.

    Returns:
        List of beam hypotheses sorted by score (best first).
    """
    if config is None:
        config = BeamSearchConfig()

    T, V = log_probs.shape
    beams = [BeamHypothesis(tokens=[], score=0.0)]

    for step in range(min(T, config.max_len)):
        candidates: list[BeamHypothesis] = []

        for beam in beams:
            for token in range(V):
                if token == config.blank_id:
                    continue

                new_tokens = beam.tokens + [token]
                ctc_score = ctc_prefix_score(log_probs[:step + 1], new_tokens, config.blank_id)

                lm_score = 0.0
                if lm is not None:
                    lm_score = lm.score(beam.tokens[-2:], token)

                combined_score = (
                    config.ctc_weight * ctc_score
                    + config.lm_weight * lm_score
                )

                length_factor = ((5 + len(new_tokens)) / 6) ** config.length_penalty
                normalized_score = combined_score / length_factor

                candidates.append(BeamHypothesis(
                    tokens=new_tokens,
                    score=normalized_score,
                    ctc_score=ctc_score,
                    lm_score=lm_score,
                ))

            length_factor = ((5 + len(beam.tokens)) / 6) ** config.length_penalty
            candidates.append(BeamHypothesis(
                tokens=beam.tokens,
                score=beam.score,
                ctc_score=beam.ctc_score,
                lm_score=beam.lm_score,
            ))

        candidates.sort(key=lambda h: h.score, reverse=True)
        beams = candidates[: config.beam_width]

        if all(
            len(b.tokens) > 0 and b.tokens[-1] == config.eos_id
            for b in beams
        ):
            break

    beams.sort(key=lambda h: h.score, reverse=True)
    return beams


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Beam search decoding demo")
    parser.add_argument("--beam-width", type=int, default=5, help="Beam width")
    parser.add_argument("--time-steps", type=int, default=10, help="Number of time steps")
    parser.add_argument("--vocab-size", type=int, default=20, help="Vocabulary size")
    args = parser.parse_args()

    T, V = args.time_steps, args.vocab_size
    logits = np.random.randn(T, V)
    log_probs = logits - np.log(np.sum(np.exp(logits), axis=1, keepdims=True))

    lm = NgramLanguageModel(order=2)
    lm.train([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [1, 3, 5, 7, 9]])

    config = BeamSearchConfig(beam_width=args.beam_width, max_len=5)
    hypotheses = beam_search_decode(log_probs, config, lm)

    print(f"Beam search with width={args.beam_width}, T={T}, V={V}")
    print(f"Top {min(5, len(hypotheses))} hypotheses:")
    for i, hyp in enumerate(hypotheses[:5]):
        print(f"  {i+1}. tokens={hyp.tokens}, score={hyp.score:.4f}, "
              f"ctc={hyp.ctc_score:.4f}, lm={hyp.lm_score:.4f}")
