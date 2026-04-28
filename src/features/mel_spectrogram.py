"""Mel spectrogram extraction from raw audio waveforms.

Implements the full pipeline: pre-emphasis, framing, windowing, FFT,
mel filterbank application, and log compression. Supports both offline
(full-file) and streaming (chunk-by-chunk) modes.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class MelConfig:
    """Configuration for mel spectrogram extraction.

    Args:
        sample_rate: Audio sample rate in Hz.
        n_fft: FFT window size.
        hop_length: Hop between successive frames.
        n_mels: Number of mel filterbank channels.
        fmin: Minimum frequency for mel filterbank.
        fmax: Maximum frequency for mel filterbank.
        pre_emphasis: Pre-emphasis filter coefficient.
        window: Window function name ('hann', 'hamming').
        power: Exponent for magnitude spectrogram (2.0 for power).
        log_offset: Small constant added before log to avoid log(0).
    """

    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 160
    n_mels: int = 80
    fmin: float = 0.0
    fmax: Optional[float] = None
    pre_emphasis: float = 0.97
    window: str = "hann"
    power: float = 2.0
    log_offset: float = 1e-6


def hz_to_mel(freq: float) -> float:
    """Convert frequency in Hz to mel scale.

    Args:
        freq: Frequency in Hz.

    Returns:
        Mel-scale frequency.
    """
    return 2595.0 * math.log10(1.0 + freq / 700.0)


def mel_to_hz(mel_val: float) -> float:
    """Convert mel-scale frequency back to Hz.

    Args:
        mel_val: Mel-scale frequency.

    Returns:
        Frequency in Hz.
    """
    return 700.0 * (10.0 ** (mel_val / 2595.0) - 1.0)


def create_mel_filterbank(
    n_fft: int,
    n_mels: int,
    sample_rate: int,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    """Build a mel-scale filterbank matrix.

    Creates triangular filters evenly spaced on the mel scale, mapping
    FFT frequency bins to mel bands.

    Args:
        n_fft: FFT size (determines number of frequency bins).
        n_mels: Number of mel bands.
        sample_rate: Audio sample rate in Hz.
        fmin: Lowest frequency edge of the filterbank.
        fmax: Highest frequency edge (defaults to sample_rate / 2).

    Returns:
        Filterbank matrix of shape (n_mels, n_fft // 2 + 1).
    """
    if fmax is None:
        fmax = sample_rate / 2.0

    n_freqs = n_fft // 2 + 1
    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)

    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = np.array([mel_to_hz(m) for m in mel_points])
    bin_indices = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    filterbank = np.zeros((n_mels, n_freqs))
    for i in range(n_mels):
        left = bin_indices[i]
        center = bin_indices[i + 1]
        right = bin_indices[i + 2]

        for j in range(left, center):
            if center > left:
                filterbank[i, j] = (j - left) / (center - left)
        for j in range(center, right):
            if right > center:
                filterbank[i, j] = (right - j) / (right - center)

    return filterbank


def apply_pre_emphasis(signal: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """Apply pre-emphasis filter to boost high frequencies.

    Args:
        signal: Input waveform of shape (num_samples,).
        coeff: Pre-emphasis coefficient (typically 0.95-0.97).

    Returns:
        Pre-emphasized signal of same shape.
    """
    return np.append(signal[0], signal[1:] - coeff * signal[:-1])


def get_window(name: str, length: int) -> np.ndarray:
    """Create a window function.

    Args:
        name: Window type ('hann' or 'hamming').
        length: Window length in samples.

    Returns:
        Window array of shape (length,).
    """
    if name == "hamming":
        return np.hamming(length)
    return np.hanning(length)


def compute_stft(
    signal: np.ndarray,
    n_fft: int = 512,
    hop_length: int = 160,
    window: str = "hann",
) -> np.ndarray:
    """Compute the Short-Time Fourier Transform.

    Slides a window across the signal and computes the FFT at each position.

    Args:
        signal: Input waveform of shape (num_samples,).
        n_fft: FFT window size.
        hop_length: Number of samples between successive frames.
        window: Window function name.

    Returns:
        Complex STFT matrix of shape (num_frames, n_fft // 2 + 1).
    """
    win = get_window(window, n_fft)
    num_frames = 1 + (len(signal) - n_fft) // hop_length
    n_freqs = n_fft // 2 + 1

    stft_matrix = np.zeros((num_frames, n_freqs), dtype=np.complex128)
    for t in range(num_frames):
        start = t * hop_length
        frame = signal[start : start + n_fft] * win
        stft_matrix[t] = np.fft.rfft(frame, n=n_fft)

    return stft_matrix


def extract_mel_spectrogram(
    waveform: np.ndarray,
    config: Optional[MelConfig] = None,
) -> np.ndarray:
    """Extract log-mel spectrogram from a raw waveform.

    Full pipeline: pre-emphasis → STFT → power spectrum → mel filterbank → log.

    Args:
        waveform: Raw audio signal of shape (num_samples,), values in [-1, 1].
        config: Mel spectrogram configuration. Uses defaults if None.

    Returns:
        Log-mel spectrogram of shape (num_frames, n_mels).
    """
    if config is None:
        config = MelConfig()

    signal = apply_pre_emphasis(waveform, config.pre_emphasis)
    stft = compute_stft(signal, config.n_fft, config.hop_length, config.window)
    power_spec = np.abs(stft) ** config.power

    filterbank = create_mel_filterbank(
        config.n_fft, config.n_mels, config.sample_rate, config.fmin, config.fmax
    )
    mel_spec = power_spec @ filterbank.T
    log_mel = np.log(mel_spec + config.log_offset)

    return log_mel


class StreamingMelExtractor:
    """Streaming mel spectrogram extractor for real-time processing.

    Maintains state across audio chunks to handle window overlap at
    chunk boundaries, producing identical output to offline extraction.

    Args:
        config: Mel spectrogram configuration.
    """

    def __init__(self, config: Optional[MelConfig] = None) -> None:
        self.config = config or MelConfig()
        self._buffer: np.ndarray = np.array([], dtype=np.float64)
        self._filterbank = create_mel_filterbank(
            self.config.n_fft,
            self.config.n_mels,
            self.config.sample_rate,
            self.config.fmin,
            self.config.fmax,
        )

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Process an audio chunk and return mel frames.

        Args:
            chunk: Audio samples of shape (chunk_size,).

        Returns:
            Log-mel spectrogram frames for this chunk, shape (num_frames, n_mels).
        """
        self._buffer = np.concatenate([self._buffer, chunk])
        emphasized = apply_pre_emphasis(self._buffer, self.config.pre_emphasis)

        n_fft = self.config.n_fft
        hop = self.config.hop_length

        if len(emphasized) < n_fft:
            return np.zeros((0, self.config.n_mels))

        stft = compute_stft(emphasized, n_fft, hop, self.config.window)
        power_spec = np.abs(stft) ** self.config.power
        mel_spec = power_spec @ self._filterbank.T
        log_mel = np.log(mel_spec + self.config.log_offset)

        frames_consumed = stft.shape[0]
        samples_consumed = (frames_consumed - 1) * hop + n_fft
        overlap = n_fft - hop
        self._buffer = self._buffer[max(0, samples_consumed - overlap) :]

        return log_mel

    def reset(self) -> None:
        """Clear the internal buffer for a new stream."""
        self._buffer = np.array([], dtype=np.float64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract mel spectrogram features")
    parser.add_argument("--n-mels", type=int, default=80, help="Number of mel bands")
    parser.add_argument("--output", type=str, default=None, help="Output .npy path")
    args = parser.parse_args()

    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    waveform = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)
    waveform += 0.05 * np.random.randn(len(waveform))

    config = MelConfig(n_mels=args.n_mels)
    mel = extract_mel_spectrogram(waveform, config)
    print(f"Waveform: {waveform.shape} samples at {sr} Hz")
    print(f"Log-mel spectrogram: {mel.shape} (frames × mel bands)")
    print(f"Value range: [{mel.min():.2f}, {mel.max():.2f}]")

    streamer = StreamingMelExtractor(config)
    streaming_frames = []
    for i in range(0, len(waveform), 4000):
        frames = streamer.process_chunk(waveform[i : i + 4000])
        if frames.shape[0] > 0:
            streaming_frames.append(frames)
    if streaming_frames:
        print(f"Streaming output: {np.concatenate(streaming_frames).shape} frames")

    if args.output:
        np.save(args.output, mel)
        print(f"Saved to {args.output}")
