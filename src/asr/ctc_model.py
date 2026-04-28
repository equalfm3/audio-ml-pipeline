"""CTC-based automatic speech recognition with Conformer encoder.

Implements a Conformer encoder (convolution-augmented transformer) that
maps audio features to character/subword probabilities, trained with
Connectionist Temporal Classification (CTC) loss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CTCConfig:
    """Configuration for the CTC ASR model.

    Args:
        input_dim: Dimension of input features (e.g., 80 for mel).
        hidden_dim: Hidden dimension of the encoder.
        num_heads: Number of attention heads.
        num_layers: Number of Conformer layers.
        kernel_size: Convolution kernel size in Conformer.
        vocab_size: Output vocabulary size (including blank).
        dropout: Dropout probability.
        subsampling_factor: Input downsampling factor.
    """

    input_dim: int = 80
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 4
    kernel_size: int = 31
    vocab_size: int = 1000
    dropout: float = 0.1
    subsampling_factor: int = 4


class ConvSubsampling(nn.Module):
    """Convolutional subsampling to reduce sequence length by 4x.

    Args:
        input_dim: Input feature dimension.
        output_dim: Output dimension.
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1)
        conv_out_dim = 32 * ((input_dim + 1) // 2 + 1) // 2
        self.linear = nn.Linear(conv_out_dim, output_dim)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Subsample input features.

        Args:
            x: Input tensor of shape (batch, time, features).

        Returns:
            Subsampled tensor of shape (batch, time // 4, hidden_dim).
        """
        x = x.unsqueeze(1)
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        batch, channels, time, freq = x.shape
        x = x.permute(0, 2, 1, 3).reshape(batch, time, channels * freq)
        x = self.linear(x)
        return x


class ConformerConvModule(nn.Module):
    """Convolution module for the Conformer block.

    Args:
        hidden_dim: Hidden dimension.
        kernel_size: Depthwise convolution kernel size.
        dropout: Dropout probability.
    """

    def __init__(self, hidden_dim: int, kernel_size: int = 31, dropout: float = 0.1) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.pointwise1 = nn.Linear(hidden_dim, 2 * hidden_dim)
        padding = (kernel_size - 1) // 2
        self.depthwise = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size, padding=padding, groups=hidden_dim
        )
        self.batch_norm = nn.BatchNorm1d(hidden_dim)
        self.pointwise2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution module.

        Args:
            x: Input tensor of shape (batch, time, hidden_dim).

        Returns:
            Output tensor of same shape.
        """
        x = self.layer_norm(x)
        x = self.pointwise1(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * torch.sigmoid(x2)
        x = x.transpose(1, 2)
        x = self.depthwise(x)
        x = self.batch_norm(x)
        x = F.silu(x)
        x = x.transpose(1, 2)
        x = self.pointwise2(x)
        return self.dropout(x)


class ConformerBlock(nn.Module):
    """Single Conformer block: FFN → MHSA → Conv → FFN with half-step residuals.

    Args:
        hidden_dim: Hidden dimension.
        num_heads: Number of attention heads.
        kernel_size: Convolution kernel size.
        dropout: Dropout probability.
    """

    def __init__(
        self, hidden_dim: int, num_heads: int, kernel_size: int, dropout: float
    ) -> None:
        super().__init__()
        self.ff1_norm = nn.LayerNorm(hidden_dim)
        self.ff1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.conv_module = ConformerConvModule(hidden_dim, kernel_size, dropout)
        self.ff2_norm = nn.LayerNorm(hidden_dim)
        self.ff2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass through the Conformer block.

        Args:
            x: Input tensor of shape (batch, time, hidden_dim).
            mask: Optional attention mask.

        Returns:
            Output tensor of same shape.
        """
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        attn_in = self.attn_norm(x)
        attn_out, _ = self.self_attn(attn_in, attn_in, attn_in, key_padding_mask=mask)
        x = x + self.attn_dropout(attn_out)
        x = x + self.conv_module(x)
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


class CTCModel(nn.Module):
    """CTC-based ASR model with Conformer encoder.

    Args:
        config: Model configuration.
    """

    def __init__(self, config: CTCConfig) -> None:
        super().__init__()
        self.config = config
        self.subsampling = ConvSubsampling(config.input_dim, config.hidden_dim)
        self.pos_encoding = self._create_positional_encoding(config.hidden_dim, 5000)
        self.layers = nn.ModuleList([
            ConformerBlock(config.hidden_dim, config.num_heads, config.kernel_size, config.dropout)
            for _ in range(config.num_layers)
        ])
        self.output_proj = nn.Linear(config.hidden_dim, config.vocab_size)
        self.ctc_loss = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    def _create_positional_encoding(self, d_model: int, max_len: int) -> torch.Tensor:
        """Create sinusoidal positional encoding buffer."""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def encode(self, features: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode audio features into hidden representations."""
        x = self.subsampling(features)
        seq_len = x.size(1)
        pe = self.pos_encoding[:, :seq_len, :].to(x.device)
        x = x + pe

        mask = None
        if lengths is not None:
            out_lengths = (lengths - 1) // self.config.subsampling_factor + 1
            mask = torch.arange(seq_len, device=x.device).unsqueeze(0) >= out_lengths.unsqueeze(1)
        else:
            out_lengths = torch.full((x.size(0),), seq_len, dtype=torch.long, device=x.device)

        for layer in self.layers:
            x = layer(x, mask)

        return x, out_lengths

    def forward(
        self,
        features: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        target_lengths: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass: encode features and optionally compute CTC loss.

        Args:
            features: Input features of shape (batch, time, input_dim).
            lengths: Input sequence lengths of shape (batch,).
            targets: Target token IDs of shape (batch, max_target_len).
            target_lengths: Target lengths of shape (batch,).

        Returns:
            Dictionary with 'log_probs', 'lengths', and optionally 'loss'.
        """
        encoder_out, out_lengths = self.encode(features, lengths)
        logits = self.output_proj(encoder_out)
        log_probs = F.log_softmax(logits, dim=-1)

        result = {"log_probs": log_probs, "lengths": out_lengths}

        if targets is not None and target_lengths is not None:
            log_probs_t = log_probs.transpose(0, 1)
            loss = self.ctc_loss(log_probs_t, targets, out_lengths, target_lengths)
            result["loss"] = loss

        return result

    def greedy_decode(self, features: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> list[list[int]]:
        """Greedy CTC decoding (best path without beam search)."""
        with torch.no_grad():
            result = self.forward(features, lengths)
            log_probs = result["log_probs"]
            out_lengths = result["lengths"]

        predictions = torch.argmax(log_probs, dim=-1)
        decoded = []
        for i in range(predictions.size(0)):
            seq = predictions[i, : out_lengths[i]].tolist()
            collapsed: list[int] = []
            prev = -1
            for token in seq:
                if token != 0 and token != prev:
                    collapsed.append(token)
                prev = token
            decoded.append(collapsed)

        return decoded


if __name__ == "__main__":
    config = CTCConfig(input_dim=80, hidden_dim=128, num_heads=4, num_layers=2, vocab_size=100)
    model = CTCModel(config)
    print(f"CTC Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    features = torch.randn(2, 200, config.input_dim)
    lengths = torch.tensor([200, 150])
    targets = torch.randint(1, config.vocab_size, (2, 10))
    target_lengths = torch.tensor([10, 8])

    output = model(features, lengths, targets, target_lengths)
    print(f"Log probs: {output['log_probs'].shape}, CTC loss: {output['loss'].item():.4f}")
    decoded = model.greedy_decode(features, lengths)
    print(f"Greedy decode: {[len(d) for d in decoded]} tokens per utterance")
