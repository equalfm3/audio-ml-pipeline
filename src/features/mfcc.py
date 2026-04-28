"""MFCC (Mel-Frequency Cepstral Coefficients) extraction with delta features.

Computes MFCCs from log-mel spectrograms using the Discrete Cosine Transform,
then appends first and second-order delta features for a complete 39-dimensional
feature vector per frame.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .mel_spectrogram import MelConfig, extract_mel_spectrogram


@dataclass
class MFCCConfig:
    """Configuration for MFCC extraction.

    Args:
        n_mfcc: Number of cepstral coefficients to retain.
        n_mels: Number of mel filterbank channels.
        lifter: Cepstral liftering coefficient (0 disables).
        include_energy: Whether to replace C0 with log-energy.
        delta_width: Window width for delta computation.
        use_deltas: Whether to append delta features.
        use_delta_deltas: Whether to append delta-delta features.
        normalize: Whether to apply cepstral mean normalization.
    """

    n_mfcc: int = 13
    n_mels: int = 80
    lifter: int = 22
    include_energy: bool = True
    delta_width: int = 2
    use_deltas: bool = True
    use_delta_deltas: bool = True
    normalize: bool = True


def dct_matrix(n_mfcc: int, n_mels: int) -> np.ndarray:
    """Compute the Type-II DCT matrix for MFCC extraction.

    Args:
        n_mfcc: Number of output cepstral coefficients.
        n_mels: Number of input mel bands.

    Returns:
        DCT matrix of shape (n_mfcc, n_mels).
    """
    basis = np.zeros((n_mfcc, n_mels))
    for c in range(n_mfcc):
        for k in range(n_mels):
            basis[c, k] = np.cos(np.pi * c * (k + 0.5) / n_mels)
    normalization = np.sqrt(2.0 / n_mels)
    basis *= normalization
    basis[0] *= 1.0 / np.sqrt(2.0)
    return basis


def apply_liftering(mfccs: np.ndarray, lifter: int = 22) -> np.ndarray:
    """Apply sinusoidal cepstral liftering to emphasize higher-order coefficients.

    Args:
        mfccs: MFCC matrix of shape (num_frames, n_mfcc).
        lifter: Liftering coefficient. 0 disables liftering.

    Returns:
        Liftered MFCCs of same shape.
    """
    if lifter <= 0:
        return mfccs
    n_mfcc = mfccs.shape[1]
    lift = 1.0 + (lifter / 2.0) * np.sin(np.pi * np.arange(n_mfcc) / lifter)
    return mfccs * lift


def compute_deltas(features: np.ndarray, width: int = 2) -> np.ndarray:
    """Compute delta (first derivative) features using regression.

    Uses a symmetric window of size 2*width+1 to estimate the slope
    at each frame via linear regression.

    Args:
        features: Feature matrix of shape (num_frames, n_features).
        width: Number of frames on each side of the regression window.

    Returns:
        Delta features of same shape.
    """
    num_frames, n_features = features.shape
    denominator = 2.0 * sum(n ** 2 for n in range(1, width + 1))
    deltas = np.zeros_like(features)

    for t in range(num_frames):
        for n in range(1, width + 1):
            t_plus = min(t + n, num_frames - 1)
            t_minus = max(t - n, 0)
            deltas[t] += n * (features[t_plus] - features[t_minus])
        deltas[t] /= denominator

    return deltas


def extract_mfcc(
    waveform: np.ndarray,
    mel_config: Optional[MelConfig] = None,
    mfcc_config: Optional[MFCCConfig] = None,
) -> np.ndarray:
    """Extract MFCC features from a raw waveform.

    Pipeline: waveform → log-mel spectrogram → DCT → liftering → deltas.

    Args:
        waveform: Raw audio signal of shape (num_samples,).
        mel_config: Configuration for mel spectrogram extraction.
        mfcc_config: Configuration for MFCC computation.

    Returns:
        MFCC feature matrix. Shape depends on config:
        - Base only: (num_frames, n_mfcc)
        - With deltas: (num_frames, n_mfcc * 2)
        - With delta-deltas: (num_frames, n_mfcc * 3)
    """
    if mel_config is None:
        mel_config = MelConfig()
    if mfcc_config is None:
        mfcc_config = MFCCConfig()

    mel_config = MelConfig(
        sample_rate=mel_config.sample_rate,
        n_fft=mel_config.n_fft,
        hop_length=mel_config.hop_length,
        n_mels=mfcc_config.n_mels,
        fmin=mel_config.fmin,
        fmax=mel_config.fmax,
        pre_emphasis=mel_config.pre_emphasis,
        window=mel_config.window,
        power=mel_config.power,
        log_offset=mel_config.log_offset,
    )

    log_mel = extract_mel_spectrogram(waveform, mel_config)
    dct = dct_matrix(mfcc_config.n_mfcc, mfcc_config.n_mels)
    mfccs = log_mel @ dct.T

    if mfcc_config.include_energy:
        frame_energy = np.log(np.sum(np.exp(log_mel), axis=1) + 1e-10)
        mfccs[:, 0] = frame_energy

    mfccs = apply_liftering(mfccs, mfcc_config.lifter)

    if mfcc_config.normalize:
        mfccs = mfccs - np.mean(mfccs, axis=0, keepdims=True)

    parts = [mfccs]
    if mfcc_config.use_deltas:
        deltas = compute_deltas(mfccs, mfcc_config.delta_width)
        parts.append(deltas)
        if mfcc_config.use_delta_deltas:
            delta_deltas = compute_deltas(deltas, mfcc_config.delta_width)
            parts.append(delta_deltas)

    return np.concatenate(parts, axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract MFCC features")
    parser.add_argument("--n-mfcc", type=int, default=13, help="Number of MFCCs")
    parser.add_argument("--no-deltas", action="store_true", help="Disable delta features")
    parser.add_argument("--output", type=str, default=None, help="Output .npy path")
    args = parser.parse_args()

    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    waveform = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(len(t))

    mfcc_config = MFCCConfig(
        n_mfcc=args.n_mfcc,
        use_deltas=not args.no_deltas,
        use_delta_deltas=not args.no_deltas,
    )
    features = extract_mfcc(waveform, mfcc_config=mfcc_config)

    print(f"Waveform: {len(waveform)} samples at {sr} Hz ({duration}s)")
    print(f"MFCC features: {features.shape} (frames × features)")
    print(f"  Base MFCCs: {args.n_mfcc}")
    if not args.no_deltas:
        print(f"  + Deltas: {args.n_mfcc}")
        print(f"  + Delta-deltas: {args.n_mfcc}")
        print(f"  Total: {args.n_mfcc * 3} features per frame")
    print(f"Value range: [{features.min():.3f}, {features.max():.3f}]")

    if args.output:
        np.save(args.output, features)
        print(f"Saved to {args.output}")
