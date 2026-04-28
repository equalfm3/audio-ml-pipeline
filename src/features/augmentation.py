"""Audio data augmentation for training robust models.

Implements time-domain augmentations (time stretch, pitch shift, noise injection)
and spectrogram-domain augmentations (SpecAugment: time/frequency masking).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class AugmentConfig:
    """Configuration for audio augmentation.

    Args:
        time_stretch_range: Min and max stretch factors (1.0 = no change).
        pitch_shift_range: Min and max semitone shifts.
        noise_snr_range: Min and max SNR in dB for noise injection.
        freq_mask_max: Maximum number of mel bands to mask (SpecAugment).
        time_mask_max: Maximum number of frames to mask (SpecAugment).
        num_freq_masks: Number of frequency masks to apply.
        num_time_masks: Number of time masks to apply.
    """

    time_stretch_range: tuple[float, float] = (0.8, 1.2)
    pitch_shift_range: tuple[float, float] = (-2.0, 2.0)
    noise_snr_range: tuple[float, float] = (10.0, 30.0)
    freq_mask_max: int = 15
    time_mask_max: int = 25
    num_freq_masks: int = 2
    num_time_masks: int = 2


def time_stretch(signal: np.ndarray, rate: float) -> np.ndarray:
    """Time-stretch an audio signal using phase vocoder approach.

    Stretches or compresses the signal in time without changing pitch.
    Uses overlap-add with windowed segments and resampling.

    Args:
        signal: Input waveform of shape (num_samples,).
        rate: Stretch factor. >1.0 slows down, <1.0 speeds up.

    Returns:
        Time-stretched signal.
    """
    if abs(rate - 1.0) < 1e-6:
        return signal.copy()

    n_fft = 1024
    hop = n_fft // 4

    num_frames = 1 + (len(signal) - n_fft) // hop
    if num_frames < 2:
        return signal.copy()

    window = np.hanning(n_fft)
    phase_advance = np.linspace(0, np.pi * hop, n_fft // 2 + 1, endpoint=False)

    stft_frames = []
    for i in range(num_frames):
        start = i * hop
        frame = signal[start : start + n_fft] * window
        stft_frames.append(np.fft.rfft(frame))

    new_hop = int(hop / rate)
    output_length = int(len(signal) / rate)
    output = np.zeros(output_length + n_fft)
    window_sum = np.zeros(output_length + n_fft)

    for i in range(num_frames):
        t_float = i * rate
        t_int = int(t_float)
        frac = t_float - t_int

        if t_int >= num_frames - 1:
            frame_spec = stft_frames[-1]
        else:
            mag0 = np.abs(stft_frames[t_int])
            mag1 = np.abs(stft_frames[min(t_int + 1, num_frames - 1)])
            phase0 = np.angle(stft_frames[t_int])

            mag_interp = (1 - frac) * mag0 + frac * mag1
            phase_interp = phase0 + phase_advance * frac
            frame_spec = mag_interp * np.exp(1j * phase_interp)

        frame_signal = np.fft.irfft(frame_spec, n=n_fft) * window
        out_start = i * new_hop
        out_end = out_start + n_fft

        if out_end <= len(output):
            output[out_start:out_end] += frame_signal
            window_sum[out_start:out_end] += window ** 2

    nonzero = window_sum > 1e-8
    output[nonzero] /= window_sum[nonzero]

    return output[:output_length]


def pitch_shift(signal: np.ndarray, semitones: float, sample_rate: int = 16000) -> np.ndarray:
    """Shift the pitch of an audio signal by a given number of semitones.

    Combines time stretching with resampling to change pitch without
    changing duration.

    Args:
        signal: Input waveform of shape (num_samples,).
        semitones: Number of semitones to shift (positive = higher pitch).
        sample_rate: Audio sample rate in Hz.

    Returns:
        Pitch-shifted signal of same length as input.
    """
    if abs(semitones) < 1e-6:
        return signal.copy()

    rate = 2.0 ** (semitones / 12.0)
    stretched = time_stretch(signal, rate)

    original_length = len(signal)
    indices = np.linspace(0, len(stretched) - 1, original_length)
    int_indices = indices.astype(int)
    frac = indices - int_indices

    int_indices = np.clip(int_indices, 0, len(stretched) - 2)
    resampled = (1 - frac) * stretched[int_indices] + frac * stretched[int_indices + 1]

    return resampled


def inject_noise(
    signal: np.ndarray,
    snr_db: float = 20.0,
    noise_type: str = "gaussian",
) -> np.ndarray:
    """Add noise to an audio signal at a specified SNR.

    Args:
        signal: Clean input waveform of shape (num_samples,).
        snr_db: Signal-to-noise ratio in decibels.
        noise_type: Type of noise ('gaussian', 'uniform', 'pink').

    Returns:
        Noisy signal of same shape.
    """
    signal_power = np.mean(signal ** 2)
    if signal_power < 1e-10:
        return signal.copy()

    noise_power = signal_power / (10.0 ** (snr_db / 10.0))

    if noise_type == "uniform":
        noise = np.random.uniform(-1, 1, len(signal))
        noise = noise * np.sqrt(noise_power * 3)
    elif noise_type == "pink":
        white = np.random.randn(len(signal))
        fft = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(len(signal))
        freqs[0] = 1.0
        fft /= np.sqrt(freqs)
        noise = np.fft.irfft(fft, n=len(signal))
        noise = noise * np.sqrt(noise_power / (np.mean(noise ** 2) + 1e-10))
    else:
        noise = np.random.randn(len(signal)) * np.sqrt(noise_power)

    return signal + noise


def spec_augment(
    spectrogram: np.ndarray,
    config: Optional[AugmentConfig] = None,
) -> np.ndarray:
    """Apply SpecAugment to a spectrogram (time and frequency masking).

    Randomly masks contiguous blocks of frequency bands and time frames,
    forcing the model to be robust to missing information.

    Args:
        spectrogram: Input spectrogram of shape (num_frames, n_features).
        config: Augmentation configuration.

    Returns:
        Augmented spectrogram of same shape.
    """
    if config is None:
        config = AugmentConfig()

    augmented = spectrogram.copy()
    num_frames, n_features = augmented.shape

    for _ in range(config.num_freq_masks):
        f = np.random.randint(0, min(config.freq_mask_max, n_features) + 1)
        f0 = np.random.randint(0, max(n_features - f, 1))
        augmented[:, f0 : f0 + f] = 0.0

    for _ in range(config.num_time_masks):
        t = np.random.randint(0, min(config.time_mask_max, num_frames) + 1)
        t0 = np.random.randint(0, max(num_frames - t, 1))
        augmented[t0 : t0 + t, :] = 0.0

    return augmented


def random_augment(
    signal: np.ndarray,
    config: Optional[AugmentConfig] = None,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Apply a random combination of time-domain augmentations.

    Randomly selects and applies time stretch, pitch shift, and noise
    injection with parameters sampled from the configured ranges.

    Args:
        signal: Input waveform of shape (num_samples,).
        config: Augmentation configuration.
        sample_rate: Audio sample rate in Hz.

    Returns:
        Augmented waveform.
    """
    if config is None:
        config = AugmentConfig()

    augmented = signal.copy()

    if np.random.random() < 0.5:
        rate = np.random.uniform(*config.time_stretch_range)
        augmented = time_stretch(augmented, rate)
        if len(augmented) > len(signal):
            augmented = augmented[: len(signal)]
        elif len(augmented) < len(signal):
            augmented = np.pad(augmented, (0, len(signal) - len(augmented)))

    if np.random.random() < 0.5:
        semitones = np.random.uniform(*config.pitch_shift_range)
        augmented = pitch_shift(augmented, semitones, sample_rate)

    if np.random.random() < 0.5:
        snr = np.random.uniform(*config.noise_snr_range)
        noise_type = np.random.choice(["gaussian", "pink", "uniform"])
        augmented = inject_noise(augmented, snr, noise_type)

    return augmented


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audio data augmentation demo")
    parser.add_argument("--duration", type=float, default=1.0, help="Signal duration (s)")
    parser.add_argument("--sr", type=int, default=16000, help="Sample rate")
    args = parser.parse_args()

    sr = args.sr
    t = np.linspace(0, args.duration, int(sr * args.duration), endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 440 * t)

    print(f"Original signal: {len(signal)} samples, RMS={np.sqrt(np.mean(signal**2)):.4f}")

    stretched = time_stretch(signal, 1.2)
    print(f"Time stretch (1.2x): {len(stretched)} samples")

    shifted = pitch_shift(signal, 3.0, sr)
    print(f"Pitch shift (+3 semitones): {len(shifted)} samples")

    noisy = inject_noise(signal, snr_db=20.0)
    noise_rms = np.sqrt(np.mean((noisy - signal) ** 2))
    print(f"Noise injection (20dB SNR): noise RMS={noise_rms:.4f}")

    spec = np.random.randn(100, 80)
    augmented_spec = spec_augment(spec)
    masked_ratio = np.sum(augmented_spec == 0) / augmented_spec.size
    print(f"SpecAugment: {masked_ratio:.1%} of spectrogram masked")

    aug = random_augment(signal, sample_rate=sr)
    print(f"Random augment: {len(aug)} samples, RMS={np.sqrt(np.mean(aug**2)):.4f}")
