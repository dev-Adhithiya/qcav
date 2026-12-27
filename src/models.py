"""Quantum and classical classifiers used in the QCAV experiments."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantum import BatchedPQC


class QuantumClassifier(nn.Module):
    def __init__(self, n_qubits=8, n_layers=4, n_classes=3, hidden=32, bases=("Z",)):
        super().__init__()
        self.n_qubits = n_qubits
        self.bases = tuple(bases)
        self.pqc = BatchedPQC(n_qubits=n_qubits, n_layers=n_layers)
        meas_dim = n_qubits * len(self.bases)
        self.head = nn.Sequential(
            nn.Linear(meas_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def measure(self, features: torch.Tensor) -> torch.Tensor:
        return self.pqc(features, bases=self.bases)

    def logits_from_measurement(self, meas: torch.Tensor) -> torch.Tensor:
        return self.head(meas)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.logits_from_measurement(self.measure(features))


class ClassicalCNN(nn.Module):
    """Small CNN with a comparable parameter budget to the hybrid QNN."""

    def __init__(self, n_classes=3):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.fc1 = nn.Linear(16 * 4 * 4, 32)
        self.fc2 = nn.Linear(32, n_classes)

    def activations(self, images: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(images))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.flatten(1)
        return F.relu(self.fc1(x))

    def logits_from_activation(self, act: torch.Tensor) -> torch.Tensor:
        return self.fc2(act)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.logits_from_activation(self.activations(images))
