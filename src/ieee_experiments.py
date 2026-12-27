"""IEEE-strength experiments: Fashion-MNIST, noise, multi-seed QCAV."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fashion_data import CLASS_NAMES, CONCEPTS, load_fashion_splits
from models import ClassicalCNN, QuantumClassifier
from qcav import collect_concept_sets, directional_sensitivity, fit_cav, qtcav_score
from run_experiments import accuracy, set_seed, train_model

FIG = ROOT / "figures"
RES = ROOT / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (42, 43, 44)


@torch.no_grad()
def measure_dataset(model, dataset, device, noise_p=0.0, shot_std=0.0, seed=0):
    model.eval()
    feats = torch.from_numpy(dataset.features).to(device)
    outs = []
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    for i in range(0, len(feats), 256):
        e = model.measure(feats[i : i + 256])
        if noise_p > 0:
            e = (1.0 - noise_p) * e
        if shot_std > 0:
            e = e + shot_std * torch.randn(e.shape, device=device, generator=rng)
            e = torch.clamp(e, -1.0, 1.0)
        outs.append(e.cpu().numpy())
    return np.concatenate(outs, axis=0)


def noisy_accuracy(model, dataset, device, noise_p=0.0, shot_std=0.0, seed=0):
    meas = measure_dataset(model, dataset, device, noise_p, shot_std, seed)
    logits = []
    model.eval()
    with torch.no_grad():
        ten = torch.from_numpy(meas).to(device)
        for i in range(0, len(ten), 256):
            logits.append(model.logits_from_measurement(ten[i : i + 256]).argmax(-1).cpu().numpy())
    pred = np.concatenate(logits)
    return float((pred == dataset.labels).mean())


def qcav_suite(model, probe, device, concepts, class_names, noise_p=0.0, shot_std=0.0, seed=42):
    meas = measure_dataset(model, probe, device, noise_p, shot_std, seed)
    acts = torch.tensor(meas, device=device, dtype=torch.float32)
    out = {"separability": {}, "qtcav": {}}
    cavs = {}
    for concept in concepts:
        pos, neg = collect_concept_sets(meas, probe.concepts[concept], max_per_side=250)
        if len(pos) < 20 or len(neg) < 20:
            out["separability"][concept] = float("nan")
            continue
        fit = fit_cav(pos, neg, seed=seed)
        cavs[concept] = fit["vector"]
        out["separability"][concept] = fit["accuracy"]
        out["qtcav"][concept] = {}
        for k, cname in enumerate(class_names):
            mask = probe.labels == k
            if mask.sum() == 0:
                continue
            # noisy measurements still go through the clean head
            sens = directional_sensitivity(model.logits_from_measurement, acts[mask], fit["vector"], k)
            out["qtcav"][concept][cname] = qtcav_score(sens)
    return out, cavs, meas


def train_or_load(seed, train, val, test):
    set_seed(seed)
    model = QuantumClassifier(n_classes=3).to(DEVICE)
    ckpt = RES / f"fashion_qnn_seed{seed}.pt"
    train_loader = DataLoader(train, batch_size=128, shuffle=True)
    val_loader = DataLoader(val, batch_size=128)
    test_loader = DataLoader(test, batch_size=128)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        hist, best = [], accuracy(model, val_loader, DEVICE, True)
    else:
        hist, best = train_model(model, train_loader, val_loader, DEVICE, True, 25, 0.02)
        torch.save(model.state_dict(), ckpt)
    test_acc = accuracy(model, test_loader, DEVICE, True)
    return model, hist, best, test_acc


def plot_fashion_samples(dataset, path):
    fig, axes = plt.subplots(3, 6, figsize=(7.2, 3.8))
    rng = np.random.default_rng(0)
    for row in range(3):
        idxs = np.where(dataset.labels == row)[0]
        pick = rng.choice(idxs, 6, replace=False)
        for col, i in enumerate(pick):
            axes[row, col].imshow(dataset.images[i], cmap="gray", vmin=0, vmax=1)
            axes[row, col].axis("off")
        axes[row, 0].set_ylabel(CLASS_NAMES[row])
    fig.suptitle("Fashion-MNIST superclasses, resized to 16x16")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_noise(noise_rows, path):
    ps = [r["p"] for r in noise_rows]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(ps, [r["acc"] for r in noise_rows], marker="o", label="Accuracy")
    ax.plot(ps, [r["sep_footwear"] for r in noise_rows], marker="s", label="Probe: is_footwear")
    ax.plot(ps, [r["qtcav_footwear"] for r in noise_rows], marker="^", label="QTCAV: is_footwear / footwear")
    ax.set_xlabel("Depolarizing-style shrinkage p")
    ax.set_ylabel("Score")
    ax.set_ylim(0.3, 1.02)
    ax.legend()
    ax.set_title("Noise robustness of classification and QCAV")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_fashion_qtcav(qtcav, path):
    concepts = [c for c in CONCEPTS if c in qtcav]
    mat = np.array([[qtcav[c].get(k, np.nan) for k in CLASS_NAMES] for c in concepts])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(3), CLASS_NAMES)
    ax.set_yticks(range(len(concepts)), concepts)
    for i in range(len(concepts)):
        for j in range(3):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Fashion-MNIST QTCAV scores")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    print("device", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")

    seed_rows = []
    models = {}
    splits = {}
    for seed in SEEDS:
        print(f"\n=== Fashion seed {seed} ===")
        train, val, test, probe = load_fashion_splits(seed=seed)
        if seed == 42:
            plot_fashion_samples(train, FIG / "fashion_samples.png")
        model, hist, best, test_acc = train_or_load(seed, train, val, test)
        print(f"val={best:.3f} test={test_acc:.3f}")
        seed_rows.append({"seed": seed, "val": float(best), "test": float(test_acc)})
        models[seed] = model
        splits[seed] = (train, val, test, probe)

    # CNN baseline seed 42
    train, val, test, probe = splits[42]
    cnn = ClassicalCNN(n_classes=3).to(DEVICE)
    cnn_ckpt = RES / "fashion_cnn.pt"
    train_loader = DataLoader(train, batch_size=128, shuffle=True)
    val_loader = DataLoader(val, batch_size=128)
    test_loader = DataLoader(test, batch_size=128)
    if cnn_ckpt.exists():
        cnn.load_state_dict(torch.load(cnn_ckpt, map_location=DEVICE, weights_only=True))
        cnn_best = accuracy(cnn, val_loader, DEVICE, False)
    else:
        _, cnn_best = train_model(cnn, train_loader, val_loader, DEVICE, False, 12, 1e-3)
        torch.save(cnn.state_dict(), cnn_ckpt)
    cnn_test = accuracy(cnn, test_loader, DEVICE, False)
    print("CNN test", cnn_test)

    # QCAV seed 42 and multi-seed separability
    model = models[42]
    suite42, cavs, _ = qcav_suite(model, probe, DEVICE, CONCEPTS, CLASS_NAMES, seed=42)
    print("sep42", suite42["separability"])
    print("qtcav42", json.dumps(suite42["qtcav"], indent=2))
    plot_fashion_qtcav(suite42["qtcav"], FIG / "fashion_qtcav.png")

    multi = {c: [] for c in CONCEPTS}
    for seed in SEEDS:
        _, _, _, probe_s = splits[seed]
        suite, _, _ = qcav_suite(models[seed], probe_s, DEVICE, CONCEPTS, CLASS_NAMES, seed=seed)
        for c in CONCEPTS:
            multi[c].append(suite["separability"].get(c, float("nan")))

    # Noise sweep on seed 42
    noise_rows = []
    for p in (0.0, 0.05, 0.10, 0.20):
        acc = noisy_accuracy(model, test, DEVICE, noise_p=p, seed=42)
        suite, _, _ = qcav_suite(model, probe, DEVICE, CONCEPTS, CLASS_NAMES, noise_p=p, seed=42)
        row = {
            "p": p,
            "acc": acc,
            "sep_footwear": suite["separability"].get("is_footwear", float("nan")),
            "sep_sleeve": suite["separability"].get("has_long_sleeve", float("nan")),
            "qtcav_footwear": suite["qtcav"].get("is_footwear", {}).get("footwear", float("nan")),
            "qtcav_top": suite["qtcav"].get("is_top", {}).get("tops", float("nan")),
        }
        noise_rows.append(row)
        print("noise", row)
    plot_noise(noise_rows, FIG / "noise_robustness.png")

    # Shot-noise check
    shot_rows = []
    for std in (0.0, 0.05, 0.10):
        acc = noisy_accuracy(model, test, DEVICE, shot_std=std, seed=7)
        suite, _, _ = qcav_suite(model, probe, DEVICE, CONCEPTS, CLASS_NAMES, shot_std=std, seed=7)
        shot_rows.append({
            "std": std,
            "acc": acc,
            "sep_footwear": suite["separability"].get("is_footwear", float("nan")),
            "qtcav_footwear": suite["qtcav"].get("is_footwear", {}).get("footwear", float("nan")),
        })
        print("shot", shot_rows[-1])

    # CNN TCAV on Fashion
    cnn.eval()
    images = torch.from_numpy(probe.images).unsqueeze(1).to(DEVICE)
    cnn_acts = []
    with torch.no_grad():
        for i in range(0, len(images), 256):
            cnn_acts.append(cnn.activations(images[i : i + 256]).cpu().numpy())
    cnn_acts = np.concatenate(cnn_acts, axis=0)
    cnn_sep = {}
    cnn_tcav = {}
    acts_t = torch.tensor(cnn_acts, device=DEVICE, dtype=torch.float32)
    for concept in CONCEPTS:
        pos, neg = collect_concept_sets(cnn_acts, probe.concepts[concept], max_per_side=250)
        fit = fit_cav(pos, neg, seed=42)
        cnn_sep[concept] = fit["accuracy"]
        cnn_tcav[concept] = {}
        for k, cname in enumerate(CLASS_NAMES):
            mask = probe.labels == k
            sens = directional_sensitivity(cnn.logits_from_activation, acts_t[mask], fit["vector"], k)
            cnn_tcav[concept][cname] = qtcav_score(sens)

    out = {
        "fashion_seeds": seed_rows,
        "fashion_test_mean": float(np.mean([r["test"] for r in seed_rows])),
        "fashion_test_std": float(np.std([r["test"] for r in seed_rows])),
        "cnn_test": float(cnn_test),
        "qcav_seed42": suite42,
        "multi_sep": {
            c: {"mean": float(np.nanmean(multi[c])), "std": float(np.nanstd(multi[c]))}
            for c in CONCEPTS
        },
        "noise": noise_rows,
        "shot": shot_rows,
        "cnn_sep": cnn_sep,
        "cnn_tcav": cnn_tcav,
        "n_train": len(train),
        "n_test": len(test),
        "n_probe": len(probe),
    }
    (RES / "fashion_ieee.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("fashion_seeds", "fashion_test_mean", "cnn_test", "multi_sep", "noise", "shot")}, indent=2))


if __name__ == "__main__":
    main()
