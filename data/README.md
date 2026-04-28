# Audio Data

This directory is for audio data files. The pipeline generates synthetic data for demos,
but you can place real audio files here for processing.

## Supported Formats

- WAV (16-bit PCM, recommended)
- FLAC
- MP3 (requires ffmpeg)

## Expected Structure

```
data/
├── sample.wav          # Single audio file for quick testing
├── meeting.wav         # Multi-speaker recording for diarization
└── manifests/
    ├── train.json      # Training manifest
    └── test.json       # Test manifest
```

## Manifest Format

```json
[
  {"path": "data/audio_001.wav", "label": 0, "duration": 3.5},
  {"path": "data/audio_002.wav", "label": 1, "duration": 2.1}
]
```

## Generating Synthetic Data

The dataset module can generate synthetic waveforms for testing:

```python
from src.classification.dataset import create_synthetic_manifest, generate_synthetic_waveform

manifest = create_synthetic_manifest(num_samples=100, num_classes=4)
waveform = generate_synthetic_waveform(duration_sec=2.0, signal_type="speech")
```
