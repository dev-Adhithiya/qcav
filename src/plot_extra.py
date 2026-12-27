"""Extra figures for the completed paper."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
FIG = ROOT / "figures"

concepts = ["filled", "large", "has_corners", "is_round", "outline"]
classes = ["circle", "square", "triangle"]

# Causal validation rates
fig, ax = plt.subplots(figsize=(6.6, 3.7))
x = np.arange(len(concepts))
width = 0.25
for i, cls in enumerate(classes):
    vals = [summary["causal"][c]["causal_rate"][cls] for c in concepts]
    ax.bar(x + (i - 1) * width, vals, width=width, label=cls)
ax.axhline(0.5, color="gray", ls="--", lw=1)
ax.set_xticks(x, concepts, rotation=15)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Causal validation rate")
ax.set_title("Encoding-level perturbation test")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "causal_rates.png", dpi=160)
plt.close(fig)

# Classical TCAV heatmap
mat = np.array(
    [[summary["classical_tcav"]["qtcav"][c][k]["score"] for k in classes] for c in concepts]
)
fig, ax = plt.subplots(figsize=(6.2, 3.8))
im = ax.imshow(mat, vmin=0, vmax=1, cmap="coolwarm")
ax.set_xticks(range(3), classes)
ax.set_yticks(range(5), concepts)
for i in range(5):
    for j in range(3):
        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_title("Classical TCAV scores (CNN baseline)")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(FIG / "classical_tcav_heatmap.png", dpi=160)
plt.close(fig)
print("wrote extra figures")
