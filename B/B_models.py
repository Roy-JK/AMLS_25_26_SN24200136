"""Model definitions for Task B CNN experiments."""
# pylint: disable=invalid-name

from typing import Dict

from torch import nn
from torchvision import models


class SimpleCNN(nn.Module):
    """Lightweight CNN with three conv blocks and a small classifier."""

    def __init__(self, input_channels: int, num_classes: int, hidden_units, dropout_rate: float):
        """Init layers with specified channel widths and dropout."""
        super().__init__()
        h1, h2, h3 = hidden_units
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, h1, kernel_size=3, padding=1),
            nn.BatchNorm2d(h1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(h1, h2, kernel_size=3, padding=1),
            nn.BatchNorm2d(h2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(h2, h3, kernel_size=3, padding=1),
            nn.BatchNorm2d(h3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(h3, num_classes),
        )

    def forward(self, x):
        """Forward pass producing class logits."""
        x = self.features(x)
        return self.classifier(x)


class LeNet(nn.Module):
    """Classic LeNet-style CNN for small grayscale images."""

    def __init__(self, input_channels: int, num_classes: int):
        """Init LeNet feature extractor and classifier heads."""
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 6, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(inplace=True),
            nn.Linear(120, 84),
            nn.ReLU(inplace=True),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        """Forward pass producing class logits."""
        x = self.features(x)
        return self.classifier(x)


def build_model(name: str, params: Dict) -> nn.Module:
    """Factory to build supported CNN architectures by name."""
    name = name.lower()
    if name == "simplecnn":
        hidden_units = params.get("hidden_units", [32, 64, 128])
        if len(hidden_units) < 3:
            raise ValueError("hidden_units must provide at least three entries for SimpleCNN.")
        return SimpleCNN(
            input_channels=int(params.get("input_channels", 1)),
            num_classes=int(params.get("num_classes", 2)),
            hidden_units=hidden_units,
            dropout_rate=float(params.get("dropout_rate", 0.25)),
        )
    if name == "lenet":
        return LeNet(
            input_channels=int(params.get("input_channels", 1)),
            num_classes=int(params.get("num_classes", 2)),
        )
    if name == "resnet18":
        model = models.resnet18(weights=None)
        model.conv1 = nn.Conv2d(
            int(params.get("input_channels", 1)),
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        model.fc = nn.Linear(model.fc.in_features, int(params.get("num_classes", 2)))
        return model
    raise ValueError(f"Unsupported model name: {name}")
