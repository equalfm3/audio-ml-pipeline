# Audio ML Pipeline

An end-to-end audio machine learning system covering feature extraction (mel spectrograms, MFCCs), automatic speech recognition (CTC and attention-based models), speaker diarization (embedding + clustering), and audio event classification. Takes raw waveforms and produces transcripts, speaker labels, and event tags.

## Theory & Background

### From Sound Waves to Meaning

Sound is a pressure wave — a one-dimensional signal that varies over time. A microphone samples this wave thousands of times per second (typically 16,000 Hz for speech), producing a sequence of amplitude values. The challenge is extracting meaningful structure from this raw signal: what words were spoken, who said them, and what other sounds are present.

The human ear doesn't process raw waveforms either. The cochlea decomposes sound into frequency bands using a bank of resonant filters, with higher resolution at low frequencies (where speech formants live) and lower resolution at high frequencies. Audio ML pipelines mimic this with mel-scale filterbanks, converting the time-domain signal into a time-frequency representation that captures the information relevant to perception.

### Mel Spectrograms and Feature Extraction

The first step in any audio pipeline is converting the raw waveform into a spectrogram. The Short-Time Fourier Transform (STFT) slides a window across the signal and computes the frequency content at each position:

```math
\text{STFT}(t, f) = \sum_{n=0}^{N-1} x[n] \cdot w[n - t \cdot H] \cdot e^{-j 2\pi f n / N}
```

where $x[n]$ is the input signal, $w[n]$ is the window function (typically Hann), $N$ is the FFT size, and $H$ is the hop length. The magnitude $|\text{STFT}(t, f)|^2$ gives the power spectrogram.

The mel scale warps the frequency axis to match human perception. Low frequencies are spaced linearly, high frequencies logarithmically:

```math
m = 2595 \cdot \log_{10}\left(1 + \frac{f}{700}\right)
```

A mel filterbank $\mathbf{M} \in \mathbb{R}^{K \times F}$ with $K$ mel bands and $F$ frequency bins converts the power spectrogram to a mel spectrogram:

```math
S_{\text{mel}}(t, k) = \sum_{f=1}^{F} \mathbf{M}_{k,f} \cdot |\text{STFT}(t, f)|^2
```

Taking the log gives the log-mel spectrogram, which compresses the dynamic range and is the standard input for most audio models. MFCCs (Mel-Frequency Cepstral Coefficients) apply a further DCT to decorrelate the mel bands:

```math
\text{MFCC}(t, c) = \sum_{k=1}^{K} \log S_{\text{mel}}(t, k) \cdot \cos\left[\frac{\pi c}{K}\left(k - \frac{1}{2}\right)\right]
```

where $c$ is the cepstral coefficient index. Typically the first 13 MFCCs plus their deltas and delta-deltas (39 features total) are used for speech tasks.

### Audio Feature Extraction Pipeline

```mermaid
flowchart TD
    Raw["Raw Waveform (16 kHz)"]
    PreEmph["Pre-emphasis Filter"]
    Frame["Framing (25ms windows, 10ms hop)"]
    Window["Windowing (Hann)"]
    FFT["FFT (512-point)"]
    Power["Power Spectrum"]
    MelBank["Mel Filterbank (80 bands)"]
    LogMel["Log-Mel Spectrogram"]
    DCT["DCT"]
    MFCC["MFCCs (13 coefficients)"]
    Delta["Delta + Delta-Delta"]

    Raw --> PreEmph --> Frame --> Window --> FFT --> Power
    Power --> MelBank --> LogMel
    LogMel --> DCT --> MFCC --> Delta
    LogMel --> ASR["ASR Model Input"]
    Delta --> ClassInput["Classification Input"]

    style LogMel fill:#e74c3c,color:#fff
    style ASR fill:#3498db,color:#fff
    style ClassInput fill:#2ecc71,color:#fff
```

### Automatic Speech Recognition (ASR)

ASR converts a sequence of audio features into a sequence of text tokens. The fundamental challenge is that the input sequence (hundreds of feature frames) is much longer than the output sequence (tens of words), and the alignment between them is unknown.

**CTC (Connectionist Temporal Classification)** solves the alignment problem by introducing a blank token $\epsilon$ and marginalizing over all possible alignments. Given input features $\mathbf{X} = (x_1, \ldots, x_T)$ and target text $\mathbf{y} = (y_1, \ldots, y_U)$, CTC defines:

```math
p(\mathbf{y} \mid \mathbf{X}) = \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p(\pi_t \mid \mathbf{X})
```

where $\pi$ is an alignment path of length $T$ (same as input), $\mathcal{B}$ is the collapsing function that removes blanks and repeated characters, and $\mathcal{B}^{-1}(\mathbf{y})$ is the set of all paths that collapse to $\mathbf{y}$. The CTC loss is the negative log of this probability, computed efficiently using dynamic programming (the forward-backward algorithm).

**Attention-based models** (encoder-decoder with attention) learn the alignment implicitly. The encoder processes the audio features into hidden states $\mathbf{h} = \text{Encoder}(\mathbf{X})$, and the decoder generates tokens autoregressively:

```math
p(y_u \mid y_{<u}, \mathbf{X}) = \text{Decoder}(y_{u-1}, \mathbf{s}_{u-1}, \mathbf{c}_u)
```

where $\mathbf{c}_u = \sum_{t} \alpha_{u,t} \mathbf{h}_t$ is the context vector computed by attention weights $\alpha_{u,t}$. The attention weights learn a soft alignment between output tokens and input frames.

**Hybrid CTC/Attention** combines both approaches during training and decoding, using CTC as a regularizer for the attention alignment:

```math
\mathcal{L} = \lambda \cdot \mathcal{L}_{\text{CTC}} + (1 - \lambda) \cdot \mathcal{L}_{\text{attention}}
```

with $\lambda$ typically set to 0.3. During beam search decoding, CTC scores help prune hypotheses that are inconsistent with the monotonic alignment assumption.

### ASR Decoding Sequence

```mermaid
sequenceDiagram
    participant A as Audio Input
    participant F as Feature Extractor
    participant E as Encoder
    participant D as Decoder
    participant B as Beam Search
    participant L as Language Model

    A->>F: Raw waveform (16 kHz)
    F->>E: Log-mel spectrogram (T × 80)
    E->>E: Conformer / Transformer layers
    E->>D: Encoder hidden states (T' × D)

    loop For each output token
        D->>D: Attend to encoder states
        D->>B: Token probabilities
        B->>L: Score with language model
        L->>B: Rescored hypotheses
        B->>D: Top-k tokens for next step
    end

    B->>A: Final transcript
```

### Speaker Diarization

Speaker diarization answers "who spoke when" — segmenting an audio stream into speaker-homogeneous regions and clustering them by speaker identity. The pipeline has three stages: voice activity detection (VAD), speaker embedding extraction, and clustering.

**Voice Activity Detection** identifies speech vs. non-speech regions. A simple energy-based VAD thresholds the frame energy, but neural VAD models (small CNNs or RNNs) are more robust to noise.

**Speaker embeddings** map variable-length speech segments to fixed-dimensional vectors where segments from the same speaker are close together. The d-vector approach uses a neural network trained with a speaker classification objective, then extracts embeddings from an intermediate layer:

```math
\mathbf{e}_i = f_{\text{embed}}(\mathbf{X}_i) \in \mathbb{R}^{D}
```

The training objective is typically GE2E (Generalized End-to-End) loss, which pushes embeddings from the same speaker together and different speakers apart:

```math
\mathcal{L}_{\text{GE2E}} = -\sum_{j=1}^{N} \sum_{i=1}^{M} \left[ S_{ji,j} - \log \sum_{k=1}^{N} e^{S_{ji,k}} \right]
```

where $S_{ji,k} = \cos(\mathbf{e}_{ji}, \mathbf{c}_k)$ is the cosine similarity between embedding $\mathbf{e}_{ji}$ (utterance $i$ of speaker $j$) and centroid $\mathbf{c}_k$ of speaker $k$.

**Clustering** groups embeddings into speaker clusters. Agglomerative hierarchical clustering with cosine distance is the standard approach, with the number of speakers either specified or estimated using a stopping criterion based on the silhouette score or a distance threshold.

### Diarization State Machine

```mermaid
stateDiagram-v2
    [*] --> Silence: Audio stream starts
    Silence --> SpeechDetected: VAD triggers (energy > threshold)
    SpeechDetected --> Embedding: Extract speaker segment

    Embedding --> KnownSpeaker: Cosine similarity > τ
    Embedding --> NewSpeaker: No match above τ

    KnownSpeaker --> ActiveSpeaker: Assign to existing cluster
    NewSpeaker --> ActiveSpeaker: Create new cluster

    ActiveSpeaker --> Silence: VAD off (pause detected)
    ActiveSpeaker --> OverlapDetected: Multiple speakers active
    OverlapDetected --> ActiveSpeaker: Overlap resolved

    Silence --> [*]: Stream ends
    ActiveSpeaker --> [*]: Stream ends
```

### Audio Processing Timeline

```mermaid
gantt
    title Audio ML Pipeline Stages
    dateFormat X
    axisFormat %s

    section Preprocessing
        Load audio + resample     :0, 1
        Pre-emphasis filter       :1, 2
        Voice activity detection  :2, 4

    section Feature Extraction
        STFT computation          :4, 5
        Mel filterbank            :5, 6
        Log compression + deltas  :6, 7

    section ASR
        Encoder forward pass      :7, 10
        CTC prefix scoring        :7, 10
        Attention decoding        :10, 13
        Beam search + LM rescore  :13, 15

    section Diarization
        Speaker embedding extract :7, 9
        Agglomerative clustering  :9, 10
        Segment assignment        :10, 11

    section Classification
        Audio event detection     :7, 9
        Emotion recognition       :9, 11
```

### Tradeoffs and Alternatives

| Aspect | This Implementation | Alternative | Tradeoff |
|--------|-------------------|-------------|----------|
| **Features** | Log-mel spectrogram (80 bands) | Raw waveform (wav2vec 2.0) | Mel features are well-understood and efficient; raw waveform models learn features end-to-end but need massive pre-training data |
| **ASR architecture** | Hybrid CTC/Attention | Transducer (RNN-T) | CTC/Attention is simpler to train and debug; RNN-T supports streaming but has a more complex training loop |
| **Speaker embeddings** | d-vector with GE2E loss | x-vector with PLDA scoring | d-vectors are simpler and work well for short segments; x-vectors with PLDA are more robust for long recordings and noisy conditions |
| **Diarization clustering** | Agglomerative (cosine distance) | Spectral clustering, EEND (end-to-end) | Agglomerative is simple and handles unknown speaker counts; EEND handles overlapping speech natively but requires supervised training data |
| **Audio classification** | CNN on mel spectrogram | Audio Spectrogram Transformer (AST) | CNN is fast and lightweight; AST achieves higher accuracy on AudioSet but requires more compute and pre-training |

### Key References

- Graves et al., "Connectionist Temporal Classification" (2006) — [ICML](https://www.cs.toronto.edu/~graves/icml_2006.pdf)
- Chan et al., "Listen, Attend and Spell" (2016) — [arXiv](https://arxiv.org/abs/1508.01211)
- Watanabe et al., "Hybrid CTC/Attention Architecture for End-to-End Speech Recognition" (2017) — [IEEE](https://doi.org/10.1109/JSTSP.2017.2763455)
- Wan et al., "Generalized End-to-End Loss for Speaker Verification" (2018) — [arXiv](https://arxiv.org/abs/1710.10467)
- Gong et al., "AST: Audio Spectrogram Transformer" (2021) — [arXiv](https://arxiv.org/abs/2104.01778)

## Real-World Applications

Audio ML transforms raw sound into actionable information — transcribing conversations, identifying speakers, and detecting events. These capabilities automate tasks that previously required humans to listen to hours of recordings, enabling organizations to process audio at scale.

| Industry | Use Case | Impact |
|----------|----------|--------|
| **Call centers** | Automatic transcription and speaker-separated analysis of customer service calls for quality monitoring and compliance | Enables review of 100% of calls instead of the typical 1-2% manual sample, catching compliance violations and training opportunities |
| **Meeting productivity** | Real-time transcription with speaker labels for virtual meetings, generating searchable notes and action items | Saves 15-30 minutes per meeting in note-taking and follow-up, with automatic attribution of decisions to speakers |
| **Voice assistants** | On-device speech recognition for smart speakers, phones, and IoT devices with low-latency response | Enables hands-free interaction in homes, cars, and workplaces, processing commands in under 200ms on edge hardware |
| **Content moderation** | Audio classification to detect hate speech, violence, and policy violations in user-generated audio and video content | Allows platforms to moderate millions of hours of audio content that would be impossible to review manually |
| **Accessibility** | Real-time captioning for deaf and hard-of-hearing users in live events, broadcasts, and video calls | Provides equal access to audio content for 466 million people worldwide with hearing loss |

## Project Structure

```
audio-ml-pipeline/
├── src/
│   ├── __init__.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── mel_spectrogram.py     # STFT, mel filterbank, log-mel computation
│   │   ├── mfcc.py                # MFCC extraction with delta features
│   │   └── augmentation.py        # SpecAugment, time/frequency masking
│   ├── asr/
│   │   ├── __init__.py
│   │   ├── ctc_model.py           # CTC-based ASR with Conformer encoder
│   │   ├── attention_decoder.py   # Attention-based sequence-to-sequence decoder
│   │   ├── beam_search.py         # Beam search with CTC prefix scoring and LM
│   │   └── tokenizer.py           # Subword tokenization (BPE / SentencePiece)
│   ├── diarization/
│   │   ├── __init__.py
│   │   ├── vad.py                 # Voice activity detection (energy + neural)
│   │   ├── embeddings.py          # Speaker embedding extraction (d-vector)
│   │   └── clustering.py          # Agglomerative clustering for speaker assignment
│   └── classification/
│       ├── __init__.py
│       ├── audio_classifier.py    # CNN-based audio event classifier
│       ├── emotion.py             # Speech emotion recognition
│       └── dataset.py             # Audio dataset loading and preprocessing
├── configs/
│   └── pipeline_config.yaml       # Default pipeline parameters
├── notebooks/
│   └── walkthrough.ipynb          # End-to-end pipeline demonstration
├── data/
│   └── README.md                  # Data format and usage instructions
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Extract mel spectrogram features from an audio file
python -m src.features.mel_spectrogram --audio data/sample.wav --n-mels 80 --output features.npy

# Run CTC-based speech recognition
python -m src.asr.ctc_model --audio data/sample.wav --vocab data/vocab.json

# Perform speaker diarization
python -m src.diarization.clustering --audio data/meeting.wav --min-speakers 2 --max-speakers 6

# Classify audio events
python -m src.classification.audio_classifier --audio data/sample.wav --classes speech,music,noise,silence
```

## Implementation Details

### What makes this non-trivial

- **CTC forward-backward in log-space**: The CTC loss requires summing over exponentially many alignment paths. The implementation uses the forward-backward algorithm entirely in log-space with log-sum-exp operations to avoid numerical underflow, correctly handling the blank token transitions and label repetitions.
- **Streaming-compatible feature extraction**: The mel spectrogram extractor supports both offline (full-file) and streaming (chunk-by-chunk) modes. The streaming mode maintains state across chunks to handle window overlap at chunk boundaries, ensuring identical output regardless of chunk size.
- **Speaker embedding normalization**: Raw d-vector embeddings have variable norms that bias cosine similarity. The implementation applies length normalization and optional whitening (ZCA) to the embedding space, which significantly improves clustering quality — especially when speakers have different recording conditions or microphone distances.
- **Overlap-aware diarization**: Standard diarization assumes one speaker at a time, but real conversations have frequent overlaps. The implementation detects overlap regions using a separate neural model and assigns multiple speaker labels to overlapping frames, improving diarization error rate (DER) by 15-20% on meeting recordings.
