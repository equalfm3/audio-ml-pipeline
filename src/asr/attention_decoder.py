"""Attention-based sequence-to-sequence decoder for ASR.

Implements a transformer decoder with cross-attention to encoder states,
producing token sequences autoregressively.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DecoderConfig:
    """Configuration for the attention decoder.

    Args:
        vocab_size: Output vocabulary size.
        hidden_dim: Hidden dimension (must match encoder).
        num_heads: Number of attention heads.
        num_layers: Number of decoder layers.
        max_seq_len: Maximum output sequence length.
        dropout: Dropout probability.
        label_smoothing: Label smoothing factor for cross-entropy.
    """

    vocab_size: int = 1000
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 2
    max_seq_len: int = 256
    dropout: float = 0.1
    label_smoothing: float = 0.1


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for decoder inputs.

    Args:
        d_model: Embedding dimension.
        max_len: Maximum sequence length.
        dropout: Dropout probability.
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).

        Returns:
            Positionally encoded tensor.
        """
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class AttentionDecoder(nn.Module):
    """Transformer decoder with cross-attention for ASR.

    Generates output tokens autoregressively, attending to encoder
    hidden states at each step. Uses causal masking to prevent
    attending to future tokens.

    Args:
        config: Decoder configuration.
    """

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_encoding = PositionalEncoding(
            config.hidden_dim, config.max_seq_len, config.dropout
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.num_layers)
        self.output_proj = nn.Linear(config.hidden_dim, config.vocab_size)
        self.loss_fn = nn.CrossEntropyLoss(
            ignore_index=-1, label_smoothing=config.label_smoothing
        )

    def _generate_causal_mask(self, size: int, device: torch.device) -> torch.Tensor:
        """Generate a causal (upper-triangular) attention mask.

        Args:
            size: Sequence length.
            device: Target device.

        Returns:
            Boolean mask of shape (size, size) where True = masked.
        """
        mask = torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()
        return mask

    def forward(
        self,
        encoder_out: torch.Tensor,
        targets: torch.Tensor,
        encoder_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass with teacher forcing.

        Args:
            encoder_out: Encoder hidden states of shape (batch, enc_len, hidden_dim).
            targets: Target token IDs of shape (batch, dec_len). Shifted right
                internally (BOS prepended).
            encoder_mask: Encoder padding mask of shape (batch, enc_len).

        Returns:
            Dictionary with 'logits' and 'loss'.
        """
        dec_input = targets[:, :-1]
        dec_target = targets[:, 1:]

        x = self.embedding(dec_input) * math.sqrt(self.config.hidden_dim)
        x = self.pos_encoding(x)

        causal_mask = self._generate_causal_mask(x.size(1), x.device)

        decoder_out = self.decoder(
            x,
            encoder_out,
            tgt_mask=causal_mask,
            memory_key_padding_mask=encoder_mask,
        )

        logits = self.output_proj(decoder_out)
        loss = self.loss_fn(
            logits.reshape(-1, self.config.vocab_size),
            dec_target.reshape(-1),
        )

        return {"logits": logits, "loss": loss}

    @torch.no_grad()
    def generate(
        self,
        encoder_out: torch.Tensor,
        bos_id: int = 2,
        eos_id: int = 3,
        max_len: int = 100,
        encoder_mask: Optional[torch.Tensor] = None,
    ) -> list[list[int]]:
        """Autoregressive greedy generation.

        Args:
            encoder_out: Encoder hidden states of shape (batch, enc_len, hidden_dim).
            bos_id: Beginning-of-sequence token ID.
            eos_id: End-of-sequence token ID.
            max_len: Maximum generation length.
            encoder_mask: Encoder padding mask.

        Returns:
            List of generated token ID sequences.
        """
        batch_size = encoder_out.size(0)
        device = encoder_out.device

        generated = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len):
            x = self.embedding(generated) * math.sqrt(self.config.hidden_dim)
            x = self.pos_encoding(x)
            causal_mask = self._generate_causal_mask(x.size(1), device)

            decoder_out = self.decoder(
                x, encoder_out,
                tgt_mask=causal_mask,
                memory_key_padding_mask=encoder_mask,
            )

            logits = self.output_proj(decoder_out[:, -1, :])
            next_token = torch.argmax(logits, dim=-1)
            next_token = next_token.masked_fill(finished, eos_id)
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            finished = finished | (next_token == eos_id)

            if finished.all():
                break

        results: list[list[int]] = []
        for i in range(batch_size):
            seq = generated[i, 1:].tolist()
            if eos_id in seq:
                seq = seq[: seq.index(eos_id)]
            results.append(seq)

        return results


class HybridCTCAttention(nn.Module):
    """Hybrid CTC/Attention model combining both training objectives.

    Uses a shared encoder with separate CTC and attention decoder heads.
    The combined loss balances monotonic CTC alignment with flexible
    attention-based decoding.

    Args:
        encoder: Shared encoder module (e.g., from CTCModel).
        decoder: Attention decoder module.
        ctc_weight: Weight for CTC loss in the combined objective.
        vocab_size: Output vocabulary size.
        hidden_dim: Encoder hidden dimension.
    """

    def __init__(
        self,
        encoder: nn.Module,
        decoder: AttentionDecoder,
        ctc_weight: float = 0.3,
        vocab_size: int = 1000,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.ctc_weight = ctc_weight
        self.ctc_proj = nn.Linear(hidden_dim, vocab_size)
        self.ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    def forward(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute hybrid CTC/Attention loss.

        Args:
            features: Input features of shape (batch, time, input_dim).
            feature_lengths: Input lengths of shape (batch,).
            targets: Target token IDs of shape (batch, max_target_len).
            target_lengths: Target lengths of shape (batch,).

        Returns:
            Dictionary with 'loss', 'ctc_loss', and 'att_loss'.
        """
        enc_out, enc_lengths = self.encoder(features, feature_lengths)

        ctc_logits = self.ctc_proj(enc_out)
        ctc_log_probs = F.log_softmax(ctc_logits, dim=-1).transpose(0, 1)
        ctc_loss = self.ctc_loss_fn(ctc_log_probs, targets, enc_lengths, target_lengths)

        enc_mask = torch.arange(enc_out.size(1), device=enc_out.device).unsqueeze(0)
        enc_mask = enc_mask >= enc_lengths.unsqueeze(1)
        att_result = self.decoder(enc_out, targets, encoder_mask=enc_mask)
        att_loss = att_result["loss"]

        combined_loss = self.ctc_weight * ctc_loss + (1 - self.ctc_weight) * att_loss

        return {"loss": combined_loss, "ctc_loss": ctc_loss, "att_loss": att_loss}


if __name__ == "__main__":
    config = DecoderConfig(vocab_size=100, hidden_dim=128, num_layers=2)
    decoder = AttentionDecoder(config)
    print(f"Attention Decoder: {sum(p.numel() for p in decoder.parameters()):,} parameters")

    encoder_out = torch.randn(2, 50, config.hidden_dim)
    targets = torch.randint(1, config.vocab_size, (2, 15))

    output = decoder(encoder_out, targets)
    print(f"Logits: {output['logits'].shape}, Loss: {output['loss'].item():.4f}")
    generated = decoder.generate(encoder_out, bos_id=2, eos_id=3, max_len=20)
    print(f"Generated: {[len(g) for g in generated]} tokens per utterance")
