"""Speech emotion recognition from audio features.

Classifies speech segments into emotional categories (neutral, happy, sad,
angry, fearful, surprised, disgusted) using a combination of acoustic
features and a recurrent neural network.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EmotionConfig:
    """Configuration for speech emotion recognition.

    Args:
        input_dim: Input feature dimension.
        hidden_dim: RNN hidden dimension.
        num_layers: Number of RNN layers.
        num_emotions: Number of emotion classes.
        dropout: Dropout probability.
        bidirectional: Whether to use bidirectional RNN.
        emotion_names: Mapping from index to emotion name.
    """

    input_dim: int = 80
    hidden_dim: int = 128
    num_layers: int = 2
    num_emotions: int = 7
    dropout: float = 0.3
    bidirectional: bool = True
    emotion_names: dict[int, str] = field(default_factory=lambda: {
        0: "neutral", 1: "happy", 2: "sad", 3: "angry",
        4: "fearful", 5: "surprised", 6: "disgusted",
    })


class EmotionRecognizer(nn.Module):
    """RNN-based speech emotion recognition model.

    Uses a bidirectional LSTM to process mel spectrogram features,
    with attention pooling to focus on emotionally salient frames.

    Args:
        config: Emotion recognition configuration.
    """

    def __init__(self, config: EmotionConfig) -> None:
        super().__init__()
        self.config = config

        self.rnn = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
        )

        rnn_out_dim = config.hidden_dim * (2 if config.bidirectional else 1)
        self.attention = nn.Sequential(
            nn.Linear(rnn_out_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(rnn_out_dim, 64),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(64, config.num_emotions),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Classify emotion from audio features.

        Args:
            features: Mel spectrogram of shape (batch, time, input_dim).

        Returns:
            Dictionary with 'logits', 'probabilities', and 'attention_weights'.
        """
        rnn_out, _ = self.rnn(features)

        attn_scores = self.attention(rnn_out).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), rnn_out).squeeze(1)

        logits = self.classifier(context)
        probs = F.softmax(logits, dim=-1)

        return {
            "logits": logits,
            "probabilities": probs,
            "attention_weights": attn_weights,
        }

    def predict(self, features: torch.Tensor) -> list[dict[str, float | str]]:
        """Predict emotion with confidence scores.

        Args:
            features: Mel spectrogram of shape (batch, time, input_dim).

        Returns:
            List of prediction dicts with 'emotion', 'confidence', 'valence', 'arousal'.
        """
        with torch.no_grad():
            output = self.forward(features)
            probs = output["probabilities"]

        valence_map = {0: 0.0, 1: 0.8, 2: -0.7, 3: -0.5, 4: -0.6, 5: 0.3, 6: -0.8}
        arousal_map = {0: 0.0, 1: 0.6, 2: -0.4, 3: 0.9, 4: 0.7, 5: 0.8, 6: 0.3}

        predictions = []
        for i in range(probs.size(0)):
            emotion_id = torch.argmax(probs[i]).item()
            confidence = probs[i, emotion_id].item()
            emotion_name = self.config.emotion_names.get(emotion_id, f"emotion_{emotion_id}")

            valence = sum(
                probs[i, j].item() * valence_map.get(j, 0.0)
                for j in range(self.config.num_emotions)
            )
            arousal = sum(
                probs[i, j].item() * arousal_map.get(j, 0.0)
                for j in range(self.config.num_emotions)
            )

            predictions.append({
                "emotion": emotion_name,
                "emotion_id": emotion_id,
                "confidence": confidence,
                "valence": valence,
                "arousal": arousal,
            })

        return predictions


def extract_prosodic_features(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    frame_length_ms: int = 25,
    frame_shift_ms: int = 10,
) -> np.ndarray:
    """Extract prosodic features useful for emotion recognition.

    Computes frame-level energy, zero-crossing rate, and spectral
    centroid — features that capture speaking style and emotional state.

    Args:
        waveform: Input audio of shape (num_samples,).
        sample_rate: Audio sample rate in Hz.
        frame_length_ms: Frame length in milliseconds.
        frame_shift_ms: Frame shift in milliseconds.

    Returns:
        Prosodic features of shape (num_frames, 3).
    """
    frame_length = int(sample_rate * frame_length_ms / 1000)
    frame_shift = int(sample_rate * frame_shift_ms / 1000)
    num_frames = max(1, (len(waveform) - frame_length) // frame_shift + 1)

    features = np.zeros((num_frames, 3))

    for i in range(num_frames):
        start = i * frame_shift
        frame = waveform[start : start + frame_length]

        energy = np.sum(frame ** 2) / frame_length
        features[i, 0] = 10.0 * np.log10(max(energy, 1e-10))

        zcr = np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * frame_length)
        features[i, 1] = zcr

        spectrum = np.abs(np.fft.rfft(frame))
        freqs = np.fft.rfftfreq(frame_length, 1.0 / sample_rate)
        total_energy = np.sum(spectrum) + 1e-10
        centroid = np.sum(freqs * spectrum) / total_energy
        features[i, 2] = centroid / (sample_rate / 2)

    return features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speech emotion recognition demo")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden dimension")
    args = parser.parse_args()

    config = EmotionConfig(input_dim=80, hidden_dim=args.hidden_dim)
    model = EmotionRecognizer(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Emotion Recognizer: {total_params:,} parameters")

    batch_size, time_steps = 3, 150
    features = torch.randn(batch_size, time_steps, config.input_dim)

    output = model(features)
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Attention weights shape: {output['attention_weights'].shape}")

    predictions = model.predict(features)
    for i, pred in enumerate(predictions):
        print(f"  Sample {i}: {pred['emotion']} "
              f"(conf={pred['confidence']:.3f}, "
              f"valence={pred['valence']:.2f}, "
              f"arousal={pred['arousal']:.2f})")

    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    waveform = 0.5 * np.sin(2 * np.pi * 300 * t) + 0.1 * np.random.randn(sr)
    prosodic = extract_prosodic_features(waveform, sr)
    print(f"\nProsodic features: {prosodic.shape}")
    print(f"  Energy range: [{prosodic[:, 0].min():.1f}, {prosodic[:, 0].max():.1f}] dB")
    print(f"  ZCR range: [{prosodic[:, 1].min():.4f}, {prosodic[:, 1].max():.4f}]")
    print(f"  Centroid range: [{prosodic[:, 2].min():.4f}, {prosodic[:, 2].max():.4f}]")
