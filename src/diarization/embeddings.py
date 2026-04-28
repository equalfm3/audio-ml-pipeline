"""Speaker embedding extraction using d-vector networks.

Implements a TDNN (Time-Delay Neural Network) based speaker encoder
trained with GE2E (Generalized End-to-End) loss. Maps variable-length
speech segments to fixed-dimensional embeddings where same-speaker
segments cluster together.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EmbeddingConfig:
    """Configuration for speaker embedding extraction.

    Args:
        input_dim: Input feature dimension (e.g., 80 for mel).
        embedding_dim: Output embedding dimension.
        hidden_dim: Hidden layer dimension.
        num_layers: Number of TDNN layers.
        stats_pooling: Whether to use statistics pooling.
    """

    input_dim: int = 80
    embedding_dim: int = 256
    hidden_dim: int = 512
    num_layers: int = 5
    stats_pooling: bool = True


class TDNNLayer(nn.Module):
    """Time-Delay Neural Network layer with dilation.

    Applies a 1D convolution with a specific dilation to capture
    temporal context at different scales.

    Args:
        input_dim: Input feature dimension.
        output_dim: Output feature dimension.
        kernel_size: Convolution kernel size.
        dilation: Dilation factor.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int = 5,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(
            input_dim, output_dim, kernel_size,
            dilation=dilation, padding=padding,
        )
        self.batch_norm = nn.BatchNorm1d(output_dim)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply TDNN layer.

        Args:
            x: Input tensor of shape (batch, channels, time).

        Returns:
            Output tensor of shape (batch, output_dim, time).
        """
        return self.activation(self.batch_norm(self.conv(x)))


class StatisticsPooling(nn.Module):
    """Statistics pooling layer for aggregating frame-level features.

    Computes mean and standard deviation across the time dimension,
    producing a fixed-dimensional representation regardless of input length.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool frame-level features into utterance-level.

        Args:
            x: Input tensor of shape (batch, channels, time).

        Returns:
            Pooled tensor of shape (batch, channels * 2).
        """
        mean = torch.mean(x, dim=2)
        std = torch.std(x, dim=2, correction=0)
        return torch.cat([mean, std], dim=1)


class SpeakerEncoder(nn.Module):
    """TDNN-based speaker encoder for d-vector extraction.

    Processes mel spectrogram features through TDNN layers with
    increasing dilation, then pools across time to produce a
    fixed-dimensional speaker embedding.

    Args:
        config: Embedding configuration.
    """

    def __init__(self, config: EmbeddingConfig) -> None:
        super().__init__()
        self.config = config

        layers: list[nn.Module] = []
        in_dim = config.input_dim
        dilations = [1, 2, 3, 1, 1]

        for i in range(config.num_layers):
            out_dim = config.hidden_dim
            dilation = dilations[i] if i < len(dilations) else 1
            layers.append(TDNNLayer(in_dim, out_dim, kernel_size=5, dilation=dilation))
            in_dim = out_dim

        self.tdnn = nn.Sequential(*layers)
        self.stats_pool = StatisticsPooling() if config.stats_pooling else None

        pool_dim = config.hidden_dim * 2 if config.stats_pooling else config.hidden_dim
        self.embedding_layer = nn.Linear(pool_dim, config.embedding_dim)
        self.embedding_bn = nn.BatchNorm1d(config.embedding_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Extract speaker embedding from audio features.

        Args:
            features: Mel spectrogram of shape (batch, time, input_dim).

        Returns:
            L2-normalized speaker embedding of shape (batch, embedding_dim).
        """
        x = features.transpose(1, 2)
        x = self.tdnn(x)

        if self.stats_pool is not None:
            x = self.stats_pool(x)
        else:
            x = torch.mean(x, dim=2)

        x = self.embedding_layer(x)
        x = self.embedding_bn(x)
        x = F.normalize(x, p=2, dim=1)
        return x


class GE2ELoss(nn.Module):
    """Generalized End-to-End loss for speaker verification.

    Pushes embeddings from the same speaker together and different
    speakers apart using a softmax-based similarity matrix.

    Args:
        init_w: Initial scaling factor.
        init_b: Initial bias.
    """

    def __init__(self, init_w: float = 10.0, init_b: float = -5.0) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(init_w))
        self.b = nn.Parameter(torch.tensor(init_b))

    def forward(self, embeddings: torch.Tensor, num_speakers: int, num_utterances: int) -> torch.Tensor:
        """Compute GE2E loss.

        Args:
            embeddings: Speaker embeddings of shape (num_speakers * num_utterances, dim).
            num_speakers: Number of speakers in the batch.
            num_utterances: Number of utterances per speaker.

        Returns:
            Scalar loss value.
        """
        embeddings = embeddings.view(num_speakers, num_utterances, -1)
        centroids = torch.mean(embeddings, dim=1)

        loss = torch.tensor(0.0, device=embeddings.device)
        for j in range(num_speakers):
            for i in range(num_utterances):
                excl_centroid = (
                    torch.sum(embeddings[j], dim=0) - embeddings[j, i]
                ) / (num_utterances - 1)

                similarities = torch.zeros(num_speakers, device=embeddings.device)
                for k in range(num_speakers):
                    if k == j:
                        sim = F.cosine_similarity(
                            embeddings[j, i].unsqueeze(0),
                            excl_centroid.unsqueeze(0),
                        )
                    else:
                        sim = F.cosine_similarity(
                            embeddings[j, i].unsqueeze(0),
                            centroids[k].unsqueeze(0),
                        )
                    similarities[k] = self.w * sim + self.b

                loss += -similarities[j] + torch.logsumexp(similarities, dim=0)

        return loss / (num_speakers * num_utterances)


def extract_embeddings(
    encoder: SpeakerEncoder,
    features_list: list[np.ndarray],
) -> np.ndarray:
    """Extract speaker embeddings from a list of feature arrays.

    Args:
        encoder: Trained speaker encoder model.
        features_list: List of mel spectrogram arrays, each (time, input_dim).

    Returns:
        Embedding matrix of shape (num_segments, embedding_dim).
    """
    encoder.eval()
    embeddings = []

    with torch.no_grad():
        for features in features_list:
            tensor = torch.from_numpy(features).float().unsqueeze(0)
            embedding = encoder(tensor)
            embeddings.append(embedding.squeeze(0).numpy())

    return np.stack(embeddings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speaker embedding extraction demo")
    parser.add_argument("--embedding-dim", type=int, default=256, help="Embedding dimension")
    parser.add_argument("--num-speakers", type=int, default=3, help="Number of speakers")
    args = parser.parse_args()

    config = EmbeddingConfig(
        input_dim=80, embedding_dim=args.embedding_dim, hidden_dim=256, num_layers=3,
    )
    encoder = SpeakerEncoder(config)
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"Speaker Encoder: {total_params:,} parameters")

    batch_size, time_steps = 4, 200
    features = torch.randn(batch_size, time_steps, config.input_dim)
    embeddings = encoder(features)
    print(f"Input: {features.shape}")
    print(f"Embeddings: {embeddings.shape}")
    print(f"Embedding norms: {torch.norm(embeddings, dim=1).tolist()}")

    sim_matrix = F.cosine_similarity(
        embeddings.unsqueeze(0), embeddings.unsqueeze(1), dim=2
    )
    print(f"Cosine similarity matrix:\n{sim_matrix.detach().numpy().round(3)}")

    ge2e = GE2ELoss()
    n_spk, n_utt = args.num_speakers, 4
    batch_emb = torch.randn(n_spk * n_utt, config.embedding_dim)
    batch_emb = F.normalize(batch_emb, p=2, dim=1)
    loss = ge2e(batch_emb, n_spk, n_utt)
    print(f"\nGE2E loss ({n_spk} speakers, {n_utt} utterances): {loss.item():.4f}")
