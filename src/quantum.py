"""Batched statevector simulator that runs on CUDA when available."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


def _kron_apply_1q(state: torch.Tensor, gate: torch.Tensor, qubit: int, n_qubits: int) -> torch.Tensor:
    """Apply a 2x2 gate to `qubit` of a batched statevector.

    state: (B, 2**n) complex
    gate:  (B, 2, 2) or (2, 2) complex
    """
    batch = state.shape[0]
    left = 1 << qubit
    right = 1 << (n_qubits - qubit - 1)
    psi = state.reshape(batch, left, 2, right)
    if gate.dim() == 2:
        # (B, left, 2, right) x (2, 2) over the qubit axis
        psi = torch.einsum("b l i r, j i -> b l j r", psi, gate)
    else:
        psi = torch.einsum("b l i r, b j i -> b l j r", psi, gate)
    return psi.reshape(batch, 1 << n_qubits)


def _apply_cnot(state: torch.Tensor, control: int, target: int, n_qubits: int) -> torch.Tensor:
    batch = state.shape[0]
    dim = 1 << n_qubits
    idx = torch.arange(dim, device=state.device)
    c_mask = 1 << (n_qubits - control - 1)
    t_mask = 1 << (n_qubits - target - 1)
    flipped = idx ^ t_mask
    dest = torch.where((idx & c_mask) != 0, flipped, idx)
    out = torch.empty_like(state)
    out[:, dest] = state
    return out


def ry_matrix(theta: torch.Tensor) -> torch.Tensor:
    half = theta / 2
    c = torch.cos(half)
    s = torch.sin(half)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2).to(torch.complex64)


def rz_matrix(theta: torch.Tensor) -> torch.Tensor:
    half = theta / 2
    e_m = torch.exp(-1j * half.to(torch.complex64))
    e_p = torch.exp(1j * half.to(torch.complex64))
    zeros = torch.zeros_like(e_m)
    row0 = torch.stack([e_m, zeros], dim=-1)
    row1 = torch.stack([zeros, e_p], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def rx_matrix(theta: torch.Tensor) -> torch.Tensor:
    half = theta / 2
    c = torch.cos(half).to(torch.complex64)
    s = torch.sin(half).to(torch.complex64)
    row0 = torch.stack([c, -1j * s], dim=-1)
    row1 = torch.stack([-1j * s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


class BatchedPQC(nn.Module):
    """Hardware-efficient PQC with dense angle encoding.

    Encoding: for qubit i, RY(pi * x_{2i}) then RZ(pi * x_{2i+1}).
    Ansatz: L layers of Rot(phi, theta, omega) = RZ RZ RY? Standard:
        RY(a) RZ(b) RY(c) per qubit, then CNOT ring.
    Readout: <Z_i> for i in 0..n-1, optionally <X_i>, <Y_i>.
    """

    def __init__(self, n_qubits: int = 8, n_layers: int = 4, device: torch.device | None = None):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.dim = 1 << n_qubits
        self.weights = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 3))
        self._device_hint = device

    def _zero_state(self, batch: int, device: torch.device, dtype=torch.complex64) -> torch.Tensor:
        state = torch.zeros(batch, self.dim, device=device, dtype=dtype)
        state[:, 0] = 1.0
        return state

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """features: (B, 2*n_qubits) in [0, 1]."""
        batch = features.shape[0]
        device = features.device
        state = self._zero_state(batch, device)
        angles = math.pi * features
        for q in range(self.n_qubits):
            state = _kron_apply_1q(state, ry_matrix(angles[:, 2 * q]), q, self.n_qubits)
            state = _kron_apply_1q(state, rz_matrix(angles[:, 2 * q + 1]), q, self.n_qubits)
        return state

    def apply_layer(self, state: torch.Tensor, layer: int) -> torch.Tensor:
        for q in range(self.n_qubits):
            a, b, c = self.weights[layer, q]
            ones = torch.ones(state.shape[0], device=state.device, dtype=self.weights.dtype)
            state = _kron_apply_1q(state, ry_matrix(a * ones), q, self.n_qubits)
            state = _kron_apply_1q(state, rz_matrix(b * ones), q, self.n_qubits)
            state = _kron_apply_1q(state, ry_matrix(c * ones), q, self.n_qubits)
        for q in range(self.n_qubits):
            state = _apply_cnot(state, q, (q + 1) % self.n_qubits, self.n_qubits)
        return state

    def ansatz(self, state: torch.Tensor) -> torch.Tensor:
        for layer in range(self.n_layers):
            state = self.apply_layer(state, layer)
        return state

    def measure_at_depths(self, features: torch.Tensor, bases=("Z",)):
        """Return Pauli measurements after encoding and after each variational layer."""
        state = self.encode(features)
        outs = [self.pauli_expectations(state, bases=bases)]
        for layer in range(self.n_layers):
            state = self.apply_layer(state, layer)
            outs.append(self.pauli_expectations(state, bases=bases))
        return outs

    def pauli_expectations(self, state: torch.Tensor, bases: Iterable[str] = ("Z",)) -> torch.Tensor:
        """Return concatenated Pauli expectations. bases subset of {X,Y,Z}."""
        outs = []
        probs = (state.real ** 2 + state.imag ** 2)
        batch = state.shape[0]
        dim = self.dim
        idx = torch.arange(dim, device=state.device)
        for basis in bases:
            for q in range(self.n_qubits):
                mask = 1 << (self.n_qubits - q - 1)
                bit = ((idx & mask) != 0).to(state.real.dtype)
                if basis == "Z":
                    z = 1.0 - 2.0 * bit
                    exp = (probs * z).sum(dim=-1)
                elif basis == "X":
                    # <X> = sum_i Re(conj(psi_i) * psi_{i xor mask})
                    flipped = idx ^ mask
                    partner = state[:, flipped]
                    exp = (state.conj() * partner).real.sum(dim=-1)
                elif basis == "Y":
                    # <Y> = sum_i Im(conj(psi_i) * psi_{i xor mask}) * (bit ? -1 : +1)
                    flipped = idx ^ mask
                    partner = state[:, flipped]
                    sign = torch.where(bit > 0.5, -1.0, 1.0)
                    exp = ((state.conj() * partner).imag * sign).sum(dim=-1)
                else:
                    raise ValueError(basis)
                outs.append(exp)
        return torch.stack(outs, dim=-1)

    def forward(self, features: torch.Tensor, bases: Iterable[str] = ("Z",)) -> torch.Tensor:
        state = self.encode(features)
        state = self.ansatz(state)
        return self.pauli_expectations(state, bases=bases)

    def statevector(self, features: torch.Tensor) -> torch.Tensor:
        return self.ansatz(self.encode(features))


def reduced_density_features(state: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Single-qubit reduced density matrices as real features.

    For each qubit, rho = [[a, b+ic],[b-ic, 1-a]] so (a, b, c) plus we keep
    <X>, <Y>, <Z> which are affine functions of those. We return
    [<X_i>, <Y_i>, <Z_i>] which uniquely determine each 1-RDM.
    """
    pqc = BatchedPQC(n_qubits=n_qubits, n_layers=0)
    return pqc.pauli_expectations(state, bases=("X", "Y", "Z"))
