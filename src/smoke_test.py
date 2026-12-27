"""Sanity checks for the GPU statevector simulator."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantum import BatchedPQC, ry_matrix, _kron_apply_1q


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    # |+> on one qubit via RY(pi/2)|0>
    n = 1
    state = torch.zeros(1, 2, dtype=torch.complex64, device=device)
    state[:, 0] = 1
    theta = torch.tensor([math.pi / 2], device=device)
    state = _kron_apply_1q(state, ry_matrix(theta), 0, n)
    pqc = BatchedPQC(n_qubits=1, n_layers=0).to(device)
    xyz = pqc.pauli_expectations(state, bases=("X", "Y", "Z"))[0]
    print("<X,Y,Z> of RY(pi/2)|0>:", xyz.detach().cpu().tolist())
    assert abs(float(xyz[0]) - 1.0) < 1e-4, xyz
    assert abs(float(xyz[1])) < 1e-4, xyz
    assert abs(float(xyz[2])) < 1e-4, xyz

    # Random 8-qubit circuit: expectations in [-1,1], state normalized
    pqc8 = BatchedPQC(n_qubits=8, n_layers=4).to(device)
    feats = torch.rand(32, 16, device=device)
    z = pqc8(feats, bases=("Z",))
    st = pqc8.statevector(feats)
    norms = (st.real ** 2 + st.imag ** 2).sum(-1)
    print("Z range", float(z.min()), float(z.max()), "norm", float(norms.mean()), float(norms.std()))
    assert torch.all(z <= 1.0001) and torch.all(z >= -1.0001)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    # Gradient flows
    feats = feats.requires_grad_(True)
    loss = pqc8(feats).sum()
    loss.backward()
    assert feats.grad is not None and torch.isfinite(feats.grad).all()
    print("smoke test passed")


if __name__ == "__main__":
    main()
