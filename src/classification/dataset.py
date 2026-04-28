"""Audio dataset loading and preprocessing utilities.

Provides a PyTorch-compatible dataset class for loading audio files,
extracting features, and applying augmentations. Supports common
audio formats and handles variable-length sequences with padding.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from ..features.augmentation import AugmentConfig, random_augment, spec_augment
from ..features.mel_spectrogram import MelConfig, extract_mel_spectrogram


@dataclass
class DatasetConfig:
    """Configuration for audio dataset loading.

    Args:
        sample_rate: Target sample rate in Hz.
        max_duration_sec: Maximum audio duration in seconds.
        min_duration_sec: Minimum audio duration in seconds.
        augment: Whether to apply data augmentation.
        mel_config: Mel spectrogram configuration.
        augment_config: Augmentation configuration.
    """

    sample_rate: int = 16000
    max_duration_sec: float = 10.0
    min_duration_sec: float = 0.5
    augment: bool = False
    mel_config: Optional[MelConfig] = None
    augment_config: Optional[AugmentConfig] = None


def generate_synthetic_waveform(
    duration_sec: float,
    sample_rate: int = 16000,
    signal_type: str = "speech",
) -> np.ndarray:
    """Generate a synthetic audio waveform for testing.

    Creates waveforms with characteristics matching different audio types
    (speech-like formants, music harmonics, noise, silence).

    Args:
        duration_sec: Duration in seconds.
        sample_rate: Sample rate in Hz.
        signal_type: Type of signal ('speech', 'music', 'noise', 'silence').

    Returns:
        Synthetic waveform of shape (num_samples,).
    """
    num_samples = int(sample_rate * duration_sec)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)

    if signal_type == "speech":
        f0 = np.random.uniform(80, 300)
        signal = np.zeros(num_samples)
        for harmonic in range(1, 6):
            amp = 1.0 / harmonic
            signal += amp * np.sin(2 * np.pi * f0 * harmonic * t)

        envelope = np.ones(num_samples)
        num_syllables = int(duration_sec * 4)
        for _ in range(num_syllables):
            center = np.random.uniform(0, duration_sec)
            width = np.random.uniform(0.05, 0.15)
            envelope *= 1.0 + 0.5 * np.exp(-((t - center) ** 2) / (2 * width ** 2))

        signal *= envelope / np.max(np.abs(envelope) + 1e-10)
        signal += 0.02 * np.random.randn(num_samples)

    elif signal_type == "music":
        chord_freqs = [261.6, 329.6, 392.0]
        signal = np.zeros(num_samples)
        for freq in chord_freqs:
            signal += 0.3 * np.sin(2 * np.pi * freq * t)
        beat_freq = 2.0
        signal *= 0.5 + 0.5 * np.sin(2 * np.pi * beat_freq * t)
        signal += 0.01 * np.random.randn(num_samples)

    elif signal_type == "noise":
        signal = np.random.randn(num_samples)
        b = np.array([1.0, -0.97])
        filtered = np.zeros(num_samples)
        filtered[0] = signal[0]
        for i in range(1, num_samples):
            filtered[i] = signal[i] - b[1] * filtered[i - 1]
        signal = filtered

    else:
        signal = 0.001 * np.random.randn(num_samples)

    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val * 0.9

    return signal


class AudioDataset(Dataset):
    """PyTorch dataset for audio classification.

    Loads audio files from a manifest, extracts mel spectrogram features,
    and optionally applies augmentation. Handles variable-length audio
    by padding or truncating to a fixed duration.

    Args:
        manifest: List of dicts with 'path' and 'label' keys.
        config: Dataset configuration.
    """

    def __init__(
        self,
        manifest: list[dict[str, str | int]],
        config: Optional[DatasetConfig] = None,
    ) -> None:
        self.manifest = manifest
        self.config = config or DatasetConfig()
        self.mel_config = self.config.mel_config or MelConfig()
        self.augment_config = self.config.augment_config or AugmentConfig()
        self.max_samples = int(self.config.max_duration_sec * self.config.sample_rate)

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load and process a single audio sample.

        Args:
            idx: Sample index.

        Returns:
            Dictionary with 'features' (mel spectrogram) and 'label'.
        """
        entry = self.manifest[idx]
        label = int(entry["label"])

        if "waveform" in entry:
            waveform = np.array(entry["waveform"], dtype=np.float64)
        else:
            signal_type = entry.get("signal_type", "speech")
            duration = float(entry.get("duration", 2.0))
            waveform = generate_synthetic_waveform(
                duration, self.config.sample_rate, str(signal_type)
            )

        if len(waveform) > self.max_samples:
            waveform = waveform[: self.max_samples]
        elif len(waveform) < self.max_samples:
            padding = self.max_samples - len(waveform)
            waveform = np.pad(waveform, (0, padding))

        if self.config.augment:
            waveform = random_augment(waveform, self.augment_config, self.config.sample_rate)

        features = extract_mel_spectrogram(waveform, self.mel_config)

        if self.config.augment:
            features = spec_augment(features, self.augment_config)

        return {
            "features": torch.from_numpy(features).float(),
            "label": torch.tensor(label, dtype=torch.long),
        }


def create_synthetic_manifest(
    num_samples: int = 100,
    num_classes: int = 4,
    duration_range: tuple[float, float] = (1.0, 3.0),
) -> list[dict[str, str | int | float]]:
    """Create a synthetic dataset manifest for testing.

    Args:
        num_samples: Number of samples to generate.
        num_classes: Number of classes.
        duration_range: Min and max duration in seconds.

    Returns:
        List of manifest entries.
    """
    signal_types = ["speech", "music", "noise", "silence"]
    manifest = []

    for i in range(num_samples):
        label = i % num_classes
        duration = np.random.uniform(*duration_range)
        signal_type = signal_types[label % len(signal_types)]
        manifest.append({
            "id": f"sample_{i:04d}",
            "label": label,
            "duration": round(duration, 2),
            "signal_type": signal_type,
        })

    return manifest


def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Collate function for DataLoader that pads features to equal length.

    Args:
        batch: List of sample dicts from AudioDataset.

    Returns:
        Batched dictionary with padded features and labels.
    """
    max_time = max(item["features"].size(0) for item in batch)
    n_features = batch[0]["features"].size(1)

    padded_features = torch.zeros(len(batch), max_time, n_features)
    labels = torch.zeros(len(batch), dtype=torch.long)

    for i, item in enumerate(batch):
        length = item["features"].size(0)
        padded_features[i, :length] = item["features"]
        labels[i] = item["label"]

    return {"features": padded_features, "labels": labels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audio dataset demo")
    parser.add_argument("--num-samples", type=int, default=20, help="Number of samples")
    parser.add_argument("--num-classes", type=int, default=4, help="Number of classes")
    args = parser.parse_args()

    manifest = create_synthetic_manifest(args.num_samples, args.num_classes)
    print(f"Created manifest with {len(manifest)} samples, {args.num_classes} classes")

    config = DatasetConfig(max_duration_sec=2.0, augment=False)
    dataset = AudioDataset(manifest, config)
    print(f"Dataset size: {len(dataset)}")

    sample = dataset[0]
    print(f"Sample features: {sample['features'].shape}")
    print(f"Sample label: {sample['label'].item()}")

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
    batch = next(iter(loader))
    print(f"\nBatch features: {batch['features'].shape}")
    print(f"Batch labels: {batch['labels'].tolist()}")

    for sig_type in ["speech", "music", "noise", "silence"]:
        wav = generate_synthetic_waveform(1.0, 16000, sig_type)
        rms = np.sqrt(np.mean(wav ** 2))
        print(f"  {sig_type}: RMS={rms:.4f}, range=[{wav.min():.3f}, {wav.max():.3f}]")
