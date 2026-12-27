"""Synthetic 16x16 shapes with explicit concept labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


SHAPE_NAMES = ("circle", "square", "triangle")


@dataclass
class SampleMeta:
    shape: int
    filled: int
    large: int
    has_corners: int
    is_round: int
    outline: int


def _draw_circle(img: np.ndarray, cy: float, cx: float, r: float, filled: bool, val: float) -> None:
    h, w = img.shape
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    if filled:
        mask = dist <= r
    else:
        mask = (dist <= r) & (dist >= max(r - 1.4, 0.6))
    img[mask] = val


def _draw_square(img: np.ndarray, cy: float, cx: float, r: float, filled: bool, val: float) -> None:
    h, w = img.shape
    y0 = int(round(cy - r))
    y1 = int(round(cy + r))
    x0 = int(round(cx - r))
    x1 = int(round(cx + r))
    y0, x0 = max(y0, 0), max(x0, 0)
    y1, x1 = min(y1, h - 1), min(x1, w - 1)
    if filled:
        img[y0 : y1 + 1, x0 : x1 + 1] = val
    else:
        img[y0 : y1 + 1, x0] = val
        img[y0 : y1 + 1, x1] = val
        img[y0, x0 : x1 + 1] = val
        img[y1, x0 : x1 + 1] = val


def _draw_triangle(img: np.ndarray, cy: float, cx: float, r: float, filled: bool, val: float) -> None:
    h, w = img.shape
    top = (cy - r, cx)
    left = (cy + r * 0.85, cx - r)
    right = (cy + r * 0.85, cx + r)
    yy, xx = np.mgrid[:h, :w]

    def _edge(p, q, y, x):
        return (q[1] - p[1]) * (y - p[0]) - (q[0] - p[0]) * (x - p[1])

    e0 = _edge(top, left, yy, xx)
    e1 = _edge(left, right, yy, xx)
    e2 = _edge(right, top, yy, xx)
    inside = ((e0 >= 0) & (e1 >= 0) & (e2 >= 0)) | ((e0 <= 0) & (e1 <= 0) & (e2 <= 0))
    if filled:
        img[inside] = val
    else:
        # outline: inside minus eroded interior
        eroded = inside.copy()
        eroded[1:-1, 1:-1] = (
            inside[1:-1, 1:-1]
            & inside[:-2, 1:-1]
            & inside[2:, 1:-1]
            & inside[1:-1, :-2]
            & inside[1:-1, 2:]
        )
        img[inside & ~eroded] = val


def render_sample(rng: np.random.Generator, shape: int, filled: int, large: int, size: int = 16) -> np.ndarray:
    img = np.zeros((size, size), dtype=np.float32)
    r = 5.4 if large else 3.2
    cy = size / 2 + rng.uniform(-1.0, 1.0)
    cx = size / 2 + rng.uniform(-1.0, 1.0)
    val = float(rng.uniform(0.75, 1.0))
    if shape == 0:
        _draw_circle(img, cy, cx, r, bool(filled), val)
    elif shape == 1:
        _draw_square(img, cy, cx, r, bool(filled), val)
    else:
        _draw_triangle(img, cy, cx, r, bool(filled), val)
    noise = rng.normal(0.0, 0.04, size=img.shape).astype(np.float32)
    img = np.clip(img + noise, 0.0, 1.0)
    return img


def pool_4x4(img: np.ndarray) -> np.ndarray:
    """Average-pool 16x16 -> 4x4, then flatten to 16 features in [0, 1]."""
    x = img.reshape(4, 4, 4, 4).mean(axis=(1, 3))
    return x.reshape(-1).astype(np.float32)


class ShapesDataset(Dataset):
    def __init__(self, n: int, seed: int = 0, size: int = 16):
        rng = np.random.default_rng(seed)
        self.images = np.zeros((n, size, size), dtype=np.float32)
        self.labels = np.zeros(n, dtype=np.int64)
        self.concepts = {
            "filled": np.zeros(n, dtype=np.int64),
            "large": np.zeros(n, dtype=np.int64),
            "has_corners": np.zeros(n, dtype=np.int64),
            "is_round": np.zeros(n, dtype=np.int64),
            "outline": np.zeros(n, dtype=np.int64),
        }
        for i in range(n):
            shape = int(rng.integers(0, 3))
            filled = int(rng.integers(0, 2))
            large = int(rng.integers(0, 2))
            self.images[i] = render_sample(rng, shape, filled, large, size=size)
            self.labels[i] = shape
            self.concepts["filled"][i] = filled
            self.concepts["large"][i] = large
            self.concepts["has_corners"][i] = 0 if shape == 0 else 1
            self.concepts["is_round"][i] = 1 if shape == 0 else 0
            self.concepts["outline"][i] = 1 - filled
        self.features = np.stack([pool_4x4(im) for im in self.images], axis=0)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.images[idx]).unsqueeze(0),
            torch.from_numpy(self.features[idx]),
            int(self.labels[idx]),
        )


def make_splits(n_train=2400, n_val=600, n_test=600, n_probe=800, seed=42):
    train = ShapesDataset(n_train, seed=seed)
    val = ShapesDataset(n_val, seed=seed + 1)
    test = ShapesDataset(n_test, seed=seed + 2)
    probe = ShapesDataset(n_probe, seed=seed + 3)
    return train, val, test, probe
