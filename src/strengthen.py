"""Strengthen QCAV evidence: multi-seed, depth probes, causal effect sizes, figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import SHAPE_NAMES, make_splits
from models import QuantumClassifier
from qcav import CONCEPTS, collect_concept_sets, directional_sensitivity, fit_cav, qtcav_score
from run_experiments import accuracy, set_seed, train_model

FIG = ROOT / "figures"
RES = ROOT / "results"
SEEDS = (42, 43, 44)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def bootstrap_acc(y_true, y_pred, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    scores = []
    for _ in range(n):
        take = rng.choice(idx, size=len(idx), replace=True)
        scores.append(float((y_true[take] == y_pred[take]).mean()))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(np.mean(scores)), float(lo), float(hi)


@torch.no_grad()
def depth_measurements(model, dataset, device):
    feats = torch.from_numpy(dataset.features).to(device)
    buckets = [[] for _ in range(model.pqc.n_layers + 1)]
    for i in range(0, len(feats), 256):
        outs = model.pqc.measure_at_depths(feats[i : i + 256], bases=("Z",))
        for d, ten in enumerate(outs):
            buckets[d].append(ten.cpu().numpy())
    return [np.concatenate(b, axis=0) for b in buckets]


def train_seed(seed):
    set_seed(seed)
    train, val, test, probe = make_splits(seed=seed)
    train_loader = DataLoader(train, batch_size=128, shuffle=True)
    val_loader = DataLoader(val, batch_size=128)
    test_loader = DataLoader(test, batch_size=128)
    model = QuantumClassifier().to(DEVICE)
    ckpt = RES / f"qnn_seed{seed}.pt"
    if seed == 42 and (RES / "qnn.pt").exists() and not ckpt.exists():
        model.load_state_dict(torch.load(RES / "qnn.pt", map_location=DEVICE, weights_only=True))
        hist = json.loads((RES / "summary.json").read_text(encoding="utf-8")).get("q_history", [])
        best = accuracy(model, val_loader, DEVICE, True)
    elif ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        hist, best = [], accuracy(model, val_loader, DEVICE, True)
    else:
        hist, best = train_model(model, train_loader, val_loader, DEVICE, True, 35, 0.03)
        torch.save(model.state_dict(), ckpt)
    test_acc = accuracy(model, test_loader, DEVICE, True)
    return model, train, val, test, probe, hist, best, test_acc


def causal_effect(model, features, cav, epsilon=0.25, steps=40, lr=0.15):
    model.eval()
    v = torch.tensor(cav, device=features.device, dtype=features.dtype)
    with torch.no_grad():
        e0 = model.measure(features)
        logits0 = model.logits_from_measurement(e0)
        target = torch.clamp(e0 + epsilon * v, -1.0, 1.0)
    delta = torch.zeros_like(features, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        e = model.measure(torch.clamp(features + delta, 0.0, 1.0))
        torch.mean((e - target) ** 2).backward()
        opt.step()
    with torch.no_grad():
        e1 = model.measure(torch.clamp(features + delta, 0.0, 1.0))
        logits1 = model.logits_from_measurement(e1)
        dlogit = (logits1 - logits0).cpu().numpy()
        disp = e1 - e0
        cosine = ((disp * v).sum(-1) / (torch.linalg.norm(disp, dim=-1) + 1e-8)).cpu().numpy()
    return dlogit, cosine


def plot_pipeline(path):
    fig, ax = plt.subplots(figsize=(7.4, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    boxes = [
        (0.2, 1.1, "Concept sets\nP_C , N_C"),
        (2.1, 1.1, "Frozen PQC\nmeasure e(x)"),
        (4.1, 1.1, "Linear probe\nv_C"),
        (6.0, 1.1, "QTCAV\nsensitivity"),
        (8.0, 1.1, "Causal\nintervention"),
    ]
    for x, y, text in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), 1.6, 1.0, boxstyle="round,pad=0.04",
                                             facecolor="#e8eef7", edgecolor="#1f3b64"))
        ax.text(x + 0.8, y + 0.5, text, ha="center", va="center", fontsize=8)
    for x in (1.8, 3.7, 5.7, 7.6):
        ax.annotate("", xy=(x + 0.3, 1.6), xytext=(x, 1.6),
                    arrowprops=dict(arrowstyle="->", color="#1f3b64"))
    ax.set_title("QCAV pipeline on a frozen parameterized quantum circuit")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_circuit(path):
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.5, 8.5)
    ax.axis("off")
    for q in range(8):
        y = 7.5 - q
        ax.plot([0.4, 11.4], [y, y], color="#333", lw=1)
        ax.text(0.1, y, f"q{q}", va="center", fontsize=8)
        ax.add_patch(mpatches.Rectangle((1.0, y - 0.28), 1.3, 0.56, facecolor="#d9ead3", edgecolor="#333"))
        ax.text(1.65, y, "Enc", ha="center", va="center", fontsize=7)
        for L in range(4):
            x = 2.7 + L * 1.8
            ax.add_patch(mpatches.Rectangle((x, y - 0.28), 1.1, 0.56, facecolor="#cfe2f3", edgecolor="#333"))
            ax.text(x + 0.55, y, f"L{L}", ha="center", va="center", fontsize=7)
        ax.add_patch(mpatches.Rectangle((10.0, y - 0.28), 1.1, 0.56, facecolor="#f4cccc", edgecolor="#333"))
        ax.text(10.55, y, r"$\langle Z\rangle$", ha="center", va="center", fontsize=7)
    ax.set_title("8-qubit classifier: dense angle encoding, 4 hardware-efficient layers, Pauli-Z readout")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_training(histories, path):
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    for seed, hist in histories.items():
        if not hist:
            continue
        ax.plot([h["epoch"] for h in hist], [h["val_acc"] for h in hist], label=f"seed {seed}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    ax.set_title("Quantum classifier training")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_depth(depth_sep, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    xs = list(range(len(next(iter(depth_sep.values())))))
    labels = ["encode"] + [f"L{i}" for i in range(len(xs) - 1)]
    for concept, vals in depth_sep.items():
        ax.plot(xs, vals, marker="o", label=concept)
    ax.set_xticks(xs, labels)
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("Held-out probe accuracy")
    ax.set_title("Depth-resolved concept separability")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_mass(qubit_mass, path):
    concepts = list(qubit_mass)
    mat = np.array([qubit_mass[c] for c in concepts])
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_xticks(range(8), [f"q{i}" for i in range(8)])
    ax.set_yticks(range(len(concepts)), concepts)
    ax.set_title(r"Absolute QCAV mass $|\mathbf{v}_C|$ across qubits")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_gap(sep, causal_mean, path):
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for c in CONCEPTS:
        ax.scatter(sep[c], causal_mean[c], s=60)
        ax.text(sep[c] + 0.005, causal_mean[c] + 0.01, c, fontsize=8)
    ax.plot([0.6, 1.0], [0.6, 1.0], ls="--", color="gray", lw=1)
    ax.set_xlabel("Probe accuracy (readability)")
    ax.set_ylabel("Mean causal validation rate")
    ax.set_xlim(0.65, 1.02)
    ax.set_ylim(0.45, 1.05)
    ax.set_title("Readability versus causal use")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_effect(effect, path):
    concepts = list(CONCEPTS)
    x = np.arange(len(concepts))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(x - 0.18, [effect[c]["concept"] for c in concepts], 0.36, label="QCAV direction")
    ax.bar(x + 0.18, [effect[c]["random"] for c in concepts], 0.36, label="Random direction")
    ax.set_xticks(x, concepts, rotation=15)
    ax.set_ylabel("Mean aligned logit shift")
    ax.set_title("Causal effect size: concept direction vs random")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    print("device", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")

    seed_rows = []
    histories = {}
    models = {}
    probes = {}
    tests = {}
    for seed in SEEDS:
        print(f"\n=== seed {seed} ===")
        model, train, val, test, probe, hist, best, test_acc = train_seed(seed)
        print(f"val={best:.3f} test={test_acc:.3f}")
        seed_rows.append({"seed": seed, "val": best, "test": test_acc})
        histories[seed] = hist
        models[seed] = model
        probes[seed] = probe
        tests[seed] = test

    # Depth-resolved probes on seed 42
    model = models[42]
    probe = probes[42]
    test = tests[42]
    depth_meas = depth_measurements(model, probe, DEVICE)
    depth_sep = {c: [] for c in CONCEPTS}
    for d, meas in enumerate(depth_meas):
        for concept in CONCEPTS:
            pos, neg = collect_concept_sets(meas, probe.concepts[concept])
            depth_sep[concept].append(fit_cav(pos, neg, seed=42)["accuracy"])
        print(f"depth {d} sep", {c: round(depth_sep[c][-1], 3) for c in CONCEPTS})

    # Multi-seed readout separability and QTCAV for class-defining concepts
    multi = {c: {"sep": [], "qtcav_match": []} for c in CONCEPTS}
    match_class = {
        "is_round": "circle",
        "has_corners": "triangle",
        "filled": "triangle",
        "large": "triangle",
        "outline": "square",
    }
    for seed in SEEDS:
        model = models[seed]
        probe = probes[seed]
        feats = torch.from_numpy(probe.features).to(DEVICE)
        with torch.no_grad():
            meas = []
            for i in range(0, len(feats), 256):
                meas.append(model.measure(feats[i : i + 256]).cpu().numpy())
            meas = np.concatenate(meas, axis=0)
        acts = torch.tensor(meas, device=DEVICE, dtype=torch.float32)
        for concept in CONCEPTS:
            pos, neg = collect_concept_sets(meas, probe.concepts[concept])
            fit = fit_cav(pos, neg, seed=seed)
            multi[concept]["sep"].append(fit["accuracy"])
            cname = match_class[concept]
            k = SHAPE_NAMES.index(cname)
            mask = probe.labels == k
            sens = directional_sensitivity(model.logits_from_measurement, acts[mask], fit["vector"], k)
            multi[concept]["qtcav_match"].append(qtcav_score(sens))

    # Stronger causal metric on seed 42: aligned logit shift vs random
    model = models[42]
    rng = np.random.default_rng(42)
    idx = rng.choice(len(test), size=96, replace=False)
    features = torch.from_numpy(test.features[idx]).to(DEVICE)
    labels = test.labels[idx]
    with torch.no_grad():
        meas = model.measure(torch.from_numpy(probe.features).to(DEVICE)).cpu().numpy()
    cavs = {}
    for concept in CONCEPTS:
        pos, neg = collect_concept_sets(meas, probe.concepts[concept])
        cavs[concept] = fit_cav(pos, neg, seed=42)["vector"]

    effect = {}
    causal_mean = {}
    old = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    sep42 = old["qcav_z"]["separability"]
    qubit_mass = {c: np.abs(v).tolist() for c, v in
                  {c: cavs[c] for c in CONCEPTS}.items()}
    acts = model.measure(features).detach()
    for concept, cav in cavs.items():
        dlogit, cosine = causal_effect(model, features, cav)
        rnd = rng.normal(size=cav.shape).astype(np.float32)
        rnd /= np.linalg.norm(rnd) + 1e-12
        dlogit_r, _ = causal_effect(model, features, rnd)
        aligned = []
        aligned_r = []
        rates = []
        for k, cname in enumerate(SHAPE_NAMES):
            mask = labels == k
            if mask.sum() == 0:
                continue
            sens = directional_sensitivity(model.logits_from_measurement, acts[mask], cav, k)
            aligned.append(float(np.mean(dlogit[mask, k] * np.sign(sens))))
            sens_r = directional_sensitivity(model.logits_from_measurement, acts[mask], rnd, k)
            aligned_r.append(float(np.mean(dlogit_r[mask, k] * np.sign(sens_r))))
            rates.append(old["causal"][concept]["causal_rate"][cname])
        effect[concept] = {
            "concept": float(np.mean(aligned)),
            "random": float(np.mean(aligned_r)),
            "cosine": float(np.mean(cosine)),
        }
        causal_mean[concept] = float(np.mean(rates))
        print(concept, effect[concept])

    # Bootstrap CI for seed-42 test accuracy
    model = models[42]
    ys, ps = [], []
    loader = DataLoader(test, batch_size=128)
    model.eval()
    with torch.no_grad():
        for images, feats, labels_b in loader:
            pred = model(feats.to(DEVICE)).argmax(-1).cpu().numpy()
            ys.append(labels_b.numpy())
            ps.append(pred)
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    boot_mean, boot_lo, boot_hi = bootstrap_acc(y_true, y_pred)

    plot_pipeline(FIG / "pipeline.png")
    plot_circuit(FIG / "circuit.png")
    plot_training(histories, FIG / "training.png")
    plot_depth(depth_sep, FIG / "depth_separability.png")
    plot_mass(qubit_mass, FIG / "qubit_mass.png")
    plot_gap(sep42, causal_mean, FIG / "readability_causality.png")
    plot_effect(effect, FIG / "causal_effect.png")

    out = {
        "seeds": seed_rows,
        "test_mean": float(np.mean([r["test"] for r in seed_rows])),
        "test_std": float(np.std([r["test"] for r in seed_rows])),
        "bootstrap_seed42": {"mean": boot_mean, "lo": boot_lo, "hi": boot_hi},
        "depth_separability": depth_sep,
        "multi_seed": {
            c: {
                "sep_mean": float(np.mean(multi[c]["sep"])),
                "sep_std": float(np.std(multi[c]["sep"])),
                "qtcav_mean": float(np.mean(multi[c]["qtcav_match"])),
                "qtcav_std": float(np.std(multi[c]["qtcav_match"])),
                "match_class": match_class[c],
            }
            for c in CONCEPTS
        },
        "causal_effect": effect,
        "causal_mean": causal_mean,
    }
    (RES / "strengthened.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
