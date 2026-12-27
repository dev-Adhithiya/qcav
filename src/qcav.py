"""QCAV: concept probes, QTCAV scores, and causal perturbation tests."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


CONCEPTS = ("filled", "large", "has_corners", "is_round", "outline")


def fit_cav(pos: np.ndarray, neg: np.ndarray, seed: int = 0) -> dict:
    x = np.concatenate([pos, neg], axis=0)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.3, random_state=seed, stratify=y)
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_te_s = scaler.transform(x_te)
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(x_tr_s, y_tr)
    acc = float(accuracy_score(y_te, clf.predict(x_te_s)))
    # Map weight back to original coordinates: w_orig = w_scaled / scale
    w = clf.coef_[0] / scaler.scale_
    v = w / (np.linalg.norm(w) + 1e-12)
    return {"accuracy": acc, "vector": v.astype(np.float32), "scaler": scaler, "clf": clf}


def directional_sensitivity(
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    activations: torch.Tensor,
    cav: np.ndarray,
    class_idx: int,
) -> np.ndarray:
    """S_{C,k}(x) = grad_e h_k(e) · v_C for each row of activations."""
    v = torch.tensor(cav, device=activations.device, dtype=activations.dtype)
    acts = activations.detach().clone().requires_grad_(True)
    logits = logits_fn(acts)
    selected = logits[:, class_idx].sum()
    grads = torch.autograd.grad(selected, acts, create_graph=False)[0]
    scores = (grads * v).sum(dim=-1).detach().cpu().numpy()
    return scores


def qtcav_score(sensitivities: np.ndarray) -> float:
    return float((sensitivities > 0).mean())


def collect_concept_sets(meas: np.ndarray, concept_labels: np.ndarray, max_per_side: int = 200):
    pos = meas[concept_labels == 1]
    neg = meas[concept_labels == 0]
    rng = np.random.default_rng(0)
    if len(pos) > max_per_side:
        pos = pos[rng.choice(len(pos), max_per_side, replace=False)]
    if len(neg) > max_per_side:
        neg = neg[rng.choice(len(neg), max_per_side, replace=False)]
    return pos, neg


def encoding_intervention(
    model,
    features: torch.Tensor,
    cav: np.ndarray,
    epsilon: float = 0.25,
    steps: int = 40,
    lr: float = 0.15,
) -> dict:
    """Nudge encoding features so the measurement vector moves along v_C.

    Returns the mean signed change in each class logit and the realized
    cosine between the measurement displacement and v_C.
    """
    model.eval()
    device = features.device
    v = torch.tensor(cav, device=device, dtype=features.dtype)
    with torch.no_grad():
        e0 = model.measure(features)
        logits0 = model.logits_from_measurement(e0)
        target = torch.clamp(e0 + epsilon * v, -1.0, 1.0)

    delta = torch.zeros_like(features, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        x = torch.clamp(features + delta, 0.0, 1.0)
        e = model.measure(x)
        loss = torch.mean((e - target) ** 2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        x1 = torch.clamp(features + delta, 0.0, 1.0)
        e1 = model.measure(x1)
        logits1 = model.logits_from_measurement(e1)
        disp = e1 - e0
        disp_norm = torch.linalg.norm(disp, dim=-1) + 1e-8
        cosine = (disp * v).sum(dim=-1) / disp_norm
        dlogit = logits1 - logits0
    return {
        "delta_logits": dlogit.cpu().numpy(),
        "cosine": cosine.cpu().numpy(),
        "mean_cosine": float(cosine.mean().cpu()),
        "mean_disp_norm": float(disp_norm.mean().cpu()),
        "final_mse": float(torch.mean((e1 - target) ** 2).cpu()),
    }


def causal_validation_rate(
    delta_logits: np.ndarray,
    predicted_sign: np.ndarray,
    class_idx: int,
    min_abs_change: float = 1e-4,
) -> float:
    """Fraction of examples whose class-k logit moved in the predicted direction."""
    change = delta_logits[:, class_idx]
    mask = np.abs(change) >= min_abs_change
    if mask.sum() == 0:
        return float("nan")
    agree = np.sign(change[mask]) == np.sign(predicted_sign[mask])
    # predicted_sign is S_{C,k}; positive S means logit should increase
    return float(agree.mean())
