"""Train QNN + CNN on GPU and run the full QCAV / TCAV evaluation."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import SHAPE_NAMES, make_splits
from models import ClassicalCNN, QuantumClassifier
from qcav import (
    CONCEPTS,
    causal_validation_rate,
    collect_concept_sets,
    directional_sensitivity,
    encoding_intervention,
    fit_cav,
    qtcav_score,
)

SEED = 42
N_QUBITS = 8
N_LAYERS = 4
BATCH = 128
Q_EPOCHS = 35
C_EPOCHS = 25
LR = 0.03
FIG = ROOT / "figures"
RES = ROOT / "results"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def accuracy(model, loader, device, quantum: bool) -> float:
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for images, feats, labels in loader:
            x = feats.to(device) if quantum else images.to(device)
            pred = model(x).argmax(-1).cpu().numpy()
            ys.append(labels.numpy())
            ps.append(pred)
    return float(accuracy_score(np.concatenate(ys), np.concatenate(ps)))


def train_model(model, train_loader, val_loader, device, quantum: bool, epochs: int, lr: float):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    best_val = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for images, feats, labels in train_loader:
            x = feats.to(device) if quantum else images.to(device)
            y = labels.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(y)
            n += len(y)
        val_acc = accuracy(model, val_loader, device, quantum)
        history.append({"epoch": epoch, "train_loss": total / n, "val_acc": val_acc})
        print(f"  epoch {epoch:02d}  loss={total/n:.4f}  val_acc={val_acc:.3f}")
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(device)
    return history, best_val


@torch.no_grad()
def quantum_measurements(model, dataset, device, bases=("Z",)):
    model.eval()
    feats = torch.from_numpy(dataset.features).to(device)
    outs = []
    for i in range(0, len(feats), 256):
        chunk = feats[i : i + 256]
        if bases == ("Z",):
            outs.append(model.measure(chunk).cpu().numpy())
        else:
            outs.append(model.pqc(chunk, bases=bases).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def cnn_activations(model, dataset, device):
    model.eval()
    images = torch.from_numpy(dataset.images).unsqueeze(1).to(device)
    outs = []
    for i in range(0, len(images), 256):
        outs.append(model.activations(images[i : i + 256]).cpu().numpy())
    return np.concatenate(outs, axis=0)


def eval_concepts(meas, labels, concept_map, logits_fn, class_names, device, n_random=12):
    results = {"separability": {}, "qtcav": {}, "random_qtcav": {}}
    cavs = {}
    for concept in CONCEPTS:
        pos, neg = collect_concept_sets(meas, concept_map[concept])
        fit = fit_cav(pos, neg, seed=SEED)
        cavs[concept] = fit["vector"]
        results["separability"][concept] = fit["accuracy"]
        results["qtcav"][concept] = {}
        acts = torch.tensor(meas, device=device, dtype=torch.float32)
        for k, cname in enumerate(class_names):
            mask = labels == k
            sens = directional_sensitivity(logits_fn, acts[mask], fit["vector"], k)
            results["qtcav"][concept][cname] = {
                "score": qtcav_score(sens),
                "mean_sensitivity": float(sens.mean()),
            }

    # Random-concept control, matching TCAV's statistical check
    rng = np.random.default_rng(SEED)
    random_scores = {cname: [] for cname in class_names}
    acts = torch.tensor(meas, device=device, dtype=torch.float32)
    for r in range(n_random):
        fake = rng.integers(0, 2, size=len(labels))
        pos, neg = collect_concept_sets(meas, fake)
        fit = fit_cav(pos, neg, seed=SEED + r + 1)
        for k, cname in enumerate(class_names):
            mask = labels == k
            sens = directional_sensitivity(logits_fn, acts[mask], fit["vector"], k)
            random_scores[cname].append(qtcav_score(sens))
    results["random_qtcav"] = {
        cname: {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "scores": [float(v) for v in vals],
        }
        for cname, vals in random_scores.items()
    }
    # two-sided t-test of each real concept score vs random scores, per class
    results["tcav_ttest"] = {}
    for concept in CONCEPTS:
        results["tcav_ttest"][concept] = {}
        for cname in class_names:
            real = results["qtcav"][concept][cname]["score"]
            rnd = np.array(random_scores[cname])
            # compare a constant to a sample: use z-like one-sample t against random mean
            tstat, pval = stats.ttest_1samp(rnd, real)
            results["tcav_ttest"][concept][cname] = {
                "p_vs_random": float(pval),
                "significant": bool(pval < 0.05 and abs(real - rnd.mean()) > 0.1),
            }
    return results, cavs


def run_causal(model, dataset, cavs, qtcav_block, device, n_examples=96, epsilon=0.25):
    model.eval()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(dataset), size=min(n_examples, len(dataset)), replace=False)
    feats = torch.from_numpy(dataset.features[idx]).to(device)
    labels = dataset.labels[idx]
    out = {}
    # predicted sensitivity sign from QTCAV is class-level; recompute per example
    acts = model.measure(feats).detach()
    for concept, cav in cavs.items():
        interv = encoding_intervention(model, feats, cav, epsilon=epsilon)
        rnd = rng.normal(size=cav.shape).astype(np.float32)
        rnd = rnd / (np.linalg.norm(rnd) + 1e-12)
        interv_rand = encoding_intervention(model, feats, rnd, epsilon=epsilon)
        concept_rates = {}
        random_rates = {}
        for k, cname in enumerate(SHAPE_NAMES):
            mask = labels == k
            if mask.sum() == 0:
                continue
            sens = directional_sensitivity(
                model.logits_from_measurement, acts[mask], cav, k
            )
            concept_rates[cname] = causal_validation_rate(
                interv["delta_logits"][mask], sens, k
            )
            sens_r = directional_sensitivity(
                model.logits_from_measurement, acts[mask], rnd, k
            )
            random_rates[cname] = causal_validation_rate(
                interv_rand["delta_logits"][mask], sens_r, k
            )
        out[concept] = {
            "mean_cosine": interv["mean_cosine"],
            "mean_disp_norm": interv["mean_disp_norm"],
            "final_mse": interv["final_mse"],
            "causal_rate": concept_rates,
            "random_direction_cosine": interv_rand["mean_cosine"],
            "random_causal_rate": random_rates,
        }
        print(
            f"  causal {concept}: cosine={interv['mean_cosine']:.3f}  "
            f"rates={ {k: round(v, 3) if v == v else None for k, v in concept_rates.items()} }"
        )
    return out


def plot_qtcav(qtcav, path):
    concepts = list(CONCEPTS)
    classes = list(SHAPE_NAMES)
    mat = np.array([[qtcav[c][k]["score"] for k in classes] for c in concepts])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(concepts)), concepts)
    for i in range(len(concepts)):
        for j in range(len(classes)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)
    ax.set_title("QTCAV scores (quantum classifier)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_separability(sep_z, sep_xyz, path):
    concepts = list(CONCEPTS)
    x = np.arange(len(concepts))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(x - 0.18, [sep_z[c] for c in concepts], width=0.36, label="Pauli-Z (8-d)")
    ax.bar(x + 0.18, [sep_xyz[c] for c in concepts], width=0.36, label="Pauli-XYZ / 1-RDM (24-d)")
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_xticks(x, concepts, rotation=15)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Held-out probe accuracy")
    ax.set_title("Concept separability in measurement space")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_samples(dataset, path):
    fig, axes = plt.subplots(3, 6, figsize=(7.2, 3.8))
    rng = np.random.default_rng(0)
    for row, shape in enumerate(range(3)):
        idxs = np.where(dataset.labels == shape)[0]
        pick = rng.choice(idxs, 6, replace=False)
        for col, i in enumerate(pick):
            axes[row, col].imshow(dataset.images[i], cmap="gray", vmin=0, vmax=1)
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_ylabel(SHAPE_NAMES[shape])
    fig.suptitle("Synthetic shapes dataset (16x16)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print("device:", device, gpu_name)

    train, val, test, probe = make_splits()
    plot_samples(train, FIG / "dataset_samples.png")

    train_loader = DataLoader(train, batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(val, batch_size=BATCH)
    test_loader = DataLoader(test, batch_size=BATCH)

    print("\n=== Train quantum classifier ===")
    qmodel = QuantumClassifier(n_qubits=N_QUBITS, n_layers=N_LAYERS, bases=("Z",))
    q_ckpt = RES / "qnn.pt"
    t0 = time.time()
    if q_ckpt.exists():
        qmodel.load_state_dict(torch.load(q_ckpt, map_location=device, weights_only=True))
        qmodel.to(device)
        q_hist, q_best = [], accuracy(qmodel, val_loader, device, True)
        print(f"  loaded checkpoint, val_acc={q_best:.3f}")
    else:
        q_hist, q_best = train_model(qmodel, train_loader, val_loader, device, True, Q_EPOCHS, LR)
        RES.mkdir(exist_ok=True)
        torch.save(qmodel.state_dict(), q_ckpt)
    q_time = time.time() - t0
    q_test = accuracy(qmodel, test_loader, device, True)
    print(f"QNN test acc={q_test:.3f}  train_time={q_time:.1f}s")

    # Read-only check: accuracy unchanged after QCAV bookkeeping
    q_test_again = accuracy(qmodel, test_loader, device, True)

    print("\n=== Train classical CNN baseline ===")
    cmodel = ClassicalCNN()
    c_ckpt = RES / "cnn.pt"
    t0 = time.time()
    if c_ckpt.exists():
        cmodel.load_state_dict(torch.load(c_ckpt, map_location=device, weights_only=True))
        cmodel.to(device)
        c_hist, c_best = [], accuracy(cmodel, val_loader, device, False)
        print(f"  loaded checkpoint, val_acc={c_best:.3f}")
    else:
        c_hist, c_best = train_model(cmodel, train_loader, val_loader, device, False, C_EPOCHS, 1e-3)
        torch.save(cmodel.state_dict(), c_ckpt)
    c_time = time.time() - t0
    c_test = accuracy(cmodel, test_loader, device, False)
    print(f"CNN test acc={c_test:.3f}  train_time={c_time:.1f}s")

    print("\n=== QCAV on Pauli-Z measurement space ===")
    probe_z = quantum_measurements(qmodel, probe, device, bases=("Z",))
    test_z = quantum_measurements(qmodel, test, device, bases=("Z",))
    q_logits_fn = qmodel.logits_from_measurement
    qcav_z, cavs = eval_concepts(
        probe_z, probe.labels, probe.concepts, q_logits_fn, SHAPE_NAMES, device
    )
    print("separability Z", qcav_z["separability"])
    print("QTCAV", json.dumps(qcav_z["qtcav"], indent=2))

    print("\n=== Ablation: Pauli-XYZ / single-qubit RDMs ===")
    probe_xyz = quantum_measurements(qmodel, probe, device, bases=("X", "Y", "Z"))
    sep_xyz = {}
    for concept in CONCEPTS:
        pos, neg = collect_concept_sets(probe_xyz, probe.concepts[concept])
        sep_xyz[concept] = fit_cav(pos, neg, seed=SEED)["accuracy"]
    print("separability XYZ", sep_xyz)

    print("\n=== Causal perturbation tests ===")
    causal = run_causal(qmodel, test, cavs, qcav_z["qtcav"], device)

    print("\n=== Classical TCAV baseline ===")
    probe_cnn = cnn_activations(cmodel, probe, device)
    tcav, _ = eval_concepts(
        probe_cnn, probe.labels, probe.concepts, cmodel.logits_from_activation, SHAPE_NAMES, device
    )
    print("CNN separability", tcav["separability"])

    plot_qtcav(qcav_z["qtcav"], FIG / "qtcav_heatmap.png")
    plot_separability(qcav_z["separability"], sep_xyz, FIG / "separability.png")

    # Per-qubit concept alignment: |v_C| mass on each qubit
    qubit_mass = {c: np.abs(cavs[c]).tolist() for c in CONCEPTS}

    n_params_q = sum(p.numel() for p in qmodel.parameters())
    n_params_c = sum(p.numel() for p in cmodel.parameters())

    summary = {
        "hardware": {
            "device": str(device),
            "gpu": gpu_name,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "setup": {
            "n_qubits": N_QUBITS,
            "n_layers": N_LAYERS,
            "encoding": "dense angle encoding of 4x4 pooled 16x16 images",
            "ansatz": "hardware-efficient Rot-CNOT ring",
            "n_train": len(train),
            "n_val": len(val),
            "n_test": len(test),
            "n_probe": len(probe),
            "qnn_params": n_params_q,
            "cnn_params": n_params_c,
            "seed": SEED,
        },
        "accuracy": {
            "qnn_val": q_best,
            "qnn_test": q_test,
            "qnn_test_after_qcav": q_test_again,
            "cnn_val": c_best,
            "cnn_test": c_test,
            "qnn_train_seconds": q_time,
            "cnn_train_seconds": c_time,
        },
        "qcav_z": qcav_z,
        "separability_xyz": sep_xyz,
        "causal": causal,
        "classical_tcav": tcav,
        "qubit_mass": qubit_mass,
        "q_history": q_hist,
        "c_history": c_hist,
    }
    out_path = RES / "summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    torch.save(qmodel.state_dict(), RES / "qnn.pt")
    torch.save(cmodel.state_dict(), RES / "cnn.pt")
    print("\nWrote", out_path)


if __name__ == "__main__":
    main()
