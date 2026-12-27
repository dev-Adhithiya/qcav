"""Fashion-MNIST subset with superclass labels and finer concept labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Superclasses used as the classification task.
# 0 tops, 1 trousers, 2 footwear. Dress and bag are excluded.
TOPS = {0, 2, 4, 6}
TROUSER = {1}
FOOTWEAR = {5, 7, 9}

CLASS_NAMES = ("tops", "trousers", "footwear")
CONCEPTS = (
    "is_top",
    "is_trouser",
    "is_footwear",
    "has_long_sleeve",
    "is_sandal",
    "is_ankle_boot",
    "is_shirt_like",
)


def _resize_16(img: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0) / 255.0
    t = torch.nn.functional.interpolate(t, size=(16, 16), mode="bilinear", align_corners=False)
    return t.squeeze().numpy().astype(np.float32)


def _pool_4x4(img16: np.ndarray) -> np.ndarray:
    return img16.reshape(4, 4, 4, 4).mean(axis=(1, 3)).reshape(-1).astype(np.float32)


def _superclass(label: int) -> int | None:
    if label in TOPS:
        return 0
    if label in TROUSER:
        return 1
    if label in FOOTWEAR:
        return 2
    return None


def _concepts(label: int) -> dict[str, int]:
    return {
        "is_top": int(label in TOPS),
        "is_trouser": int(label in TROUSER),
        "is_footwear": int(label in FOOTWEAR),
        "has_long_sleeve": int(label in {2, 4}),  # pullover, coat
        "is_sandal": int(label == 5),
        "is_ankle_boot": int(label == 9),
        "is_shirt_like": int(label in {0, 6}),  # t-shirt, shirt
    }


class FashionSubset(Dataset):
    def __init__(self, images, features, labels, concepts, raw_labels):
        self.images = images
        self.features = features
        self.labels = labels
        self.concepts = concepts
        self.raw_labels = raw_labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.images[idx]).unsqueeze(0),
            torch.from_numpy(self.features[idx]),
            int(self.labels[idx]),
        )


def _build_split(raw, indices, max_n, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for i in indices:
        label = int(raw.targets[i])
        sc = _superclass(label)
        if sc is None:
            continue
        chosen.append(i)
    chosen = np.array(chosen)
    rng.shuffle(chosen)
    chosen = chosen[:max_n]
    images, feats, labels, raws = [], [], [], []
    concepts = {c: [] for c in CONCEPTS}
    for i in chosen:
        img = _resize_16(raw.data[i].numpy())
        images.append(img)
        feats.append(_pool_4x4(img))
        lab = int(raw.targets[i])
        labels.append(_superclass(lab))
        raws.append(lab)
        cmap = _concepts(lab)
        for c in CONCEPTS:
            concepts[c].append(cmap[c])
    return FashionSubset(
        np.stack(images),
        np.stack(feats),
        np.array(labels, dtype=np.int64),
        {c: np.array(v, dtype=np.int64) for c, v in concepts.items()},
        np.array(raws, dtype=np.int64),
    )


def load_fashion_splits(n_train=6000, n_val=1200, n_test=1500, n_probe=1200, seed=42):
    DATA_DIR.mkdir(exist_ok=True)
    train_raw = datasets.FashionMNIST(str(DATA_DIR), train=True, download=True)
    test_raw = datasets.FashionMNIST(str(DATA_DIR), train=False, download=True)
    train_idx = np.arange(len(train_raw))
    rng = np.random.default_rng(seed)
    rng.shuffle(train_idx)
    # Keep train, val, and probe disjoint.
    train = _build_split(train_raw, train_idx[:40000], n_train, seed)
    val = _build_split(train_raw, train_idx[40000:50000], n_val, seed + 1)
    probe = _build_split(train_raw, train_idx[50000:], n_probe, seed + 2)
    test = _build_split(test_raw, np.arange(len(test_raw)), n_test, seed + 3)
    return train, val, test, probe
