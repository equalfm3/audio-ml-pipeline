"""CNN-based audio event classifier on mel spectrograms.

Implements a convolutional neural network that treats mel spectrograms
as 2D images and classifies them into audio event categories (speech,
music, noise, environmental sounds, etc.).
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
class ClassifierConfig:
    """Configuration for the audio event classifier.

    Args:
        input_dim: Number of mel bands (frequency axis).
        num_classes: Number of output classes.
        channels: List of channel sizes for conv layers.
        kernel_size: Convolution kernel size.
        dropout: Dropout probability.
        class_names: Mapping from class index to name.
    """

    input_dim: int = 80
    num_classes: int = 10
    channels: list[int] = field(default_factory=lambda: [32, 64, 128, 256])
    kernel_size: int = 3
    dropout: float = 0.3
    class_names: dict[int, str] = field(default_factory=lambda: {
        0: "speech", 1: "music", 2: "noise", 3: "silence",
        4: "dog_bark", 5: "siren", 6: "car_horn", 7: "gunshot",
        8: "footsteps", 9: "applause",
    })


class ConvBlock(nn.Module):
    """Convolutional block with batch normalization and pooling.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Convolution kernel size.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply conv block.

        Args:
            x: Input tensor of shape (batch, channels, freq, time).

        Returns:
            Output tensor with halved spatial dimensions.
        """
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        return x


class AudioEventClassifier(nn.Module):
    """CNN classifier for audio event detection.

    Processes mel spectrograms through a stack of convolutional blocks,
    applies global average pooling, and classifies into event categories.

    Args:
        config: Classifier configuration.
    """

    def __init__(self, config: ClassifierConfig) -> None:
        super().__init__()
        self.config = config

        blocks: list[nn.Module] = []
        in_ch = 1
        for out_ch in config.channels:
            blocks.append(ConvBlock(in_ch, out_ch, config.kernel_size))
            in_ch = out_ch

        self.conv_blocks = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.channels[-1], 128),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(128, config.num_classes),
        )

    def forward(self, spectrogram: torch.Tensor) -> dict[str, torch.Tensor]:
        """Classify an audio spectrogram.

        Args:
            spectrogram: Mel spectrogram of shape (batch, time, freq).

        Returns:
            Dictionary with 'logits' and 'probabilities'.
        """
        x = spectrogram.unsqueeze(1).transpose(2, 3)
        x = self.conv_blocks(x)
        x = self.global_pool(x).squeeze(-1).squeeze(-1)
        logits = self.classifier(x)
        probs = F.softmax(logits, dim=-1)
        return {"logits": logits, "probabilities": probs}

    def predict(self, spectrogram: torch.Tensor) -> list[dict[str, float | str]]:
        """Predict audio event classes with confidence scores.

        Args:
            spectrogram: Mel spectrogram of shape (batch, time, freq).

        Returns:
            List of prediction dicts with 'class', 'class_id', 'confidence'.
        """
        with torch.no_grad():
            output = self.forward(spectrogram)
            probs = output["probabilities"]

        predictions = []
        for i in range(probs.size(0)):
            class_id = torch.argmax(probs[i]).item()
            confidence = probs[i, class_id].item()
            class_name = self.config.class_names.get(class_id, f"class_{class_id}")
            predictions.append({
                "class": class_name,
                "class_id": class_id,
                "confidence": confidence,
            })

        return predictions

    def predict_top_k(
        self, spectrogram: torch.Tensor, k: int = 3
    ) -> list[list[dict[str, float | str]]]:
        """Predict top-k audio event classes for each input.

        Args:
            spectrogram: Mel spectrogram of shape (batch, time, freq).
            k: Number of top predictions to return.

        Returns:
            List of lists of prediction dicts.
        """
        with torch.no_grad():
            output = self.forward(spectrogram)
            probs = output["probabilities"]

        results = []
        for i in range(probs.size(0)):
            top_k = torch.topk(probs[i], min(k, self.config.num_classes))
            preds = []
            for idx, (prob, class_id) in enumerate(zip(top_k.values, top_k.indices)):
                class_name = self.config.class_names.get(class_id.item(), f"class_{class_id.item()}")
                preds.append({
                    "rank": idx + 1,
                    "class": class_name,
                    "class_id": class_id.item(),
                    "confidence": prob.item(),
                })
            results.append(preds)

        return results


def train_step(
    model: AudioEventClassifier,
    spectrogram: torch.Tensor,
    labels: torch.Tensor,
    optimizer: torch.optim.Optimizer,
) -> float:
    """Perform a single training step.

    Args:
        model: Audio classifier model.
        spectrogram: Input mel spectrogram of shape (batch, time, freq).
        labels: Target class indices of shape (batch,).
        optimizer: Optimizer instance.

    Returns:
        Loss value for this step.
    """
    model.train()
    optimizer.zero_grad()
    output = model(spectrogram)
    loss = F.cross_entropy(output["logits"], labels)
    loss.backward()
    optimizer.step()
    return loss.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audio event classifier demo")
    parser.add_argument("--num-classes", type=int, default=10, help="Number of classes")
    parser.add_argument("--classes", type=str, default=None, help="Comma-separated class names")
    args = parser.parse_args()

    config = ClassifierConfig(num_classes=args.num_classes)
    if args.classes:
        names = args.classes.split(",")
        config.class_names = {i: name.strip() for i, name in enumerate(names)}
        config.num_classes = len(names)

    model = AudioEventClassifier(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Audio Classifier: {total_params:,} parameters")

    batch_size, time_steps = 4, 200
    spectrogram = torch.randn(batch_size, time_steps, config.input_dim)
    labels = torch.randint(0, config.num_classes, (batch_size,))

    output = model(spectrogram)
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Probabilities shape: {output['probabilities'].shape}")

    predictions = model.predict(spectrogram)
    for i, pred in enumerate(predictions):
        print(f"  Sample {i}: {pred['class']} ({pred['confidence']:.3f})")

    top_k = model.predict_top_k(spectrogram, k=3)
    print(f"\nTop-3 predictions for sample 0:")
    for pred in top_k[0]:
        print(f"  {pred['rank']}. {pred['class']} ({pred['confidence']:.3f})")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = train_step(model, spectrogram, labels, optimizer)
    print(f"\nTraining step loss: {loss:.4f}")
