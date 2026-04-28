"""Voice Activity Detection (VAD) for speech/non-speech segmentation.

Implements both energy-based and neural VAD approaches. The energy-based
method uses frame energy thresholding with smoothing, while the neural
method uses a small CNN for more robust detection in noisy conditions.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class VADConfig:
    """Configuration for voice activity detection.

    Args:
        sample_rate: Audio sample rate in Hz.
        frame_length_ms: Frame length in milliseconds.
        frame_shift_ms: Frame shift in milliseconds.
        energy_threshold: Threshold for energy-based VAD (dB below max).
        min_speech_ms: Minimum speech segment duration in ms.
        min_silence_ms: Minimum silence duration to split segments.
        smoothing_window: Number of frames for median smoothing.
        hidden_dim: Hidden dimension for neural VAD.
    """

    sample_rate: int = 16000
    frame_length_ms: int = 25
    frame_shift_ms: int = 10
    energy_threshold: float = 30.0
    min_speech_ms: int = 200
    min_silence_ms: int = 300
    smoothing_window: int = 5
    hidden_dim: int = 64


@dataclass
class SpeechSegment:
    """A detected speech segment.

    Args:
        start_sample: Start position in samples.
        end_sample: End position in samples.
        start_sec: Start time in seconds.
        end_sec: End time in seconds.
        confidence: Detection confidence (0-1).
    """

    start_sample: int
    end_sample: int
    start_sec: float
    end_sec: float
    confidence: float = 1.0


def compute_frame_energy(
    signal: np.ndarray,
    frame_length: int,
    frame_shift: int,
) -> np.ndarray:
    """Compute the energy of each frame in decibels.

    Args:
        signal: Input waveform of shape (num_samples,).
        frame_length: Frame length in samples.
        frame_shift: Frame shift in samples.

    Returns:
        Frame energies in dB of shape (num_frames,).
    """
    num_frames = max(1, (len(signal) - frame_length) // frame_shift + 1)
    energies = np.zeros(num_frames)

    for i in range(num_frames):
        start = i * frame_shift
        frame = signal[start : start + frame_length]
        energy = np.sum(frame ** 2) / frame_length
        energies[i] = 10.0 * np.log10(max(energy, 1e-10))

    return energies


def median_smooth(labels: np.ndarray, window: int) -> np.ndarray:
    """Apply median smoothing to binary frame labels.

    Args:
        labels: Binary labels of shape (num_frames,).
        window: Smoothing window size (must be odd).

    Returns:
        Smoothed labels of same shape.
    """
    if window <= 1:
        return labels.copy()

    if window % 2 == 0:
        window += 1

    half = window // 2
    smoothed = labels.copy()
    for i in range(half, len(labels) - half):
        smoothed[i] = np.median(labels[i - half : i + half + 1])

    return smoothed


def energy_vad(
    signal: np.ndarray,
    config: Optional[VADConfig] = None,
) -> list[SpeechSegment]:
    """Detect speech segments using frame energy thresholding.

    Computes frame-level energy, applies a threshold relative to the
    maximum energy, smooths the decisions, and merges short segments.

    Args:
        signal: Input waveform of shape (num_samples,).
        config: VAD configuration.

    Returns:
        List of detected speech segments.
    """
    if config is None:
        config = VADConfig()

    frame_length = int(config.sample_rate * config.frame_length_ms / 1000)
    frame_shift = int(config.sample_rate * config.frame_shift_ms / 1000)

    energies = compute_frame_energy(signal, frame_length, frame_shift)
    max_energy = np.max(energies)
    threshold = max_energy - config.energy_threshold

    labels = (energies > threshold).astype(np.float64)
    labels = median_smooth(labels, config.smoothing_window)
    labels = (labels > 0.5).astype(int)

    min_speech_frames = int(config.min_speech_ms / config.frame_shift_ms)
    min_silence_frames = int(config.min_silence_ms / config.frame_shift_ms)

    segments: list[SpeechSegment] = []
    in_speech = False
    start_frame = 0

    for i in range(len(labels)):
        if labels[i] == 1 and not in_speech:
            in_speech = True
            start_frame = i
        elif labels[i] == 0 and in_speech:
            duration = i - start_frame
            if duration >= min_speech_frames:
                start_sample = start_frame * frame_shift
                end_sample = min(i * frame_shift + frame_length, len(signal))
                segments.append(SpeechSegment(
                    start_sample=start_sample,
                    end_sample=end_sample,
                    start_sec=start_sample / config.sample_rate,
                    end_sec=end_sample / config.sample_rate,
                    confidence=float(np.mean(energies[start_frame:i] - threshold)
                                     / (max_energy - threshold + 1e-10)),
                ))
            in_speech = False

    if in_speech:
        duration = len(labels) - start_frame
        if duration >= min_speech_frames:
            start_sample = start_frame * frame_shift
            end_sample = len(signal)
            segments.append(SpeechSegment(
                start_sample=start_sample,
                end_sample=end_sample,
                start_sec=start_sample / config.sample_rate,
                end_sec=end_sample / config.sample_rate,
            ))

    merged = _merge_close_segments(segments, min_silence_frames * frame_shift, config.sample_rate)
    return merged


def _merge_close_segments(
    segments: list[SpeechSegment],
    min_gap_samples: int,
    sample_rate: int,
) -> list[SpeechSegment]:
    """Merge speech segments that are separated by short silences.

    Args:
        segments: List of speech segments.
        min_gap_samples: Minimum gap in samples to keep segments separate.
        sample_rate: Audio sample rate.

    Returns:
        Merged list of speech segments.
    """
    if len(segments) <= 1:
        return segments

    merged: list[SpeechSegment] = [segments[0]]
    for seg in segments[1:]:
        gap = seg.start_sample - merged[-1].end_sample
        if gap < min_gap_samples:
            merged[-1] = SpeechSegment(
                start_sample=merged[-1].start_sample,
                end_sample=seg.end_sample,
                start_sec=merged[-1].start_sec,
                end_sec=seg.end_sample / sample_rate,
                confidence=max(merged[-1].confidence, seg.confidence),
            )
        else:
            merged.append(seg)

    return merged


class NeuralVAD(nn.Module):
    """Small CNN-based voice activity detector.

    Processes mel spectrogram frames and outputs per-frame speech
    probabilities. More robust than energy-based VAD in noisy conditions.

    Args:
        input_dim: Input feature dimension (e.g., 80 for mel).
        hidden_dim: Hidden layer dimension.
    """

    def __init__(self, input_dim: int = 80, hidden_dim: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.fc = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.batch_norm1 = nn.BatchNorm1d(hidden_dim)
        self.batch_norm2 = nn.BatchNorm1d(hidden_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict speech probability for each frame.

        Args:
            features: Mel spectrogram of shape (batch, time, input_dim).

        Returns:
            Speech probabilities of shape (batch, time).
        """
        x = features.transpose(1, 2)
        x = self.relu(self.batch_norm1(self.conv1(x)))
        x = self.dropout(x)
        x = self.relu(self.batch_norm2(self.conv2(x)))
        x = self.dropout(x)
        x = self.relu(self.conv3(x))
        x = x.transpose(1, 2)
        logits = self.fc(x).squeeze(-1)
        return torch.sigmoid(logits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Voice activity detection demo")
    parser.add_argument("--duration", type=float, default=5.0, help="Signal duration (s)")
    parser.add_argument("--threshold", type=float, default=30.0, help="Energy threshold (dB)")
    args = parser.parse_args()

    sr = 16000
    t = np.linspace(0, args.duration, int(sr * args.duration), endpoint=False)
    signal = np.zeros_like(t)
    signal[int(0.5 * sr) : int(1.5 * sr)] = 0.5 * np.sin(2 * np.pi * 300 * t[: sr])
    signal[int(2.5 * sr) : int(4.0 * sr)] = 0.3 * np.sin(2 * np.pi * 400 * t[: int(1.5 * sr)])
    signal += 0.01 * np.random.randn(len(signal))

    config = VADConfig(energy_threshold=args.threshold)
    segments = energy_vad(signal, config)

    print(f"Signal: {args.duration}s at {sr} Hz")
    print(f"Detected {len(segments)} speech segments:")
    for i, seg in enumerate(segments):
        print(f"  {i+1}. [{seg.start_sec:.2f}s - {seg.end_sec:.2f}s] "
              f"({seg.end_sec - seg.start_sec:.2f}s, conf={seg.confidence:.2f})")

    neural_vad = NeuralVAD(input_dim=80, hidden_dim=64)
    features = torch.randn(1, 100, 80)
    probs = neural_vad(features)
    print(f"\nNeural VAD: {probs.shape} frame probabilities")
    print(f"Speech ratio: {(probs > 0.5).float().mean().item():.1%}")
