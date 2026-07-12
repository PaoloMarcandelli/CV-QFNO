#!/usr/bin/env python3
"""Plot a representative sample (initial condition + final solution) for each dataset.

Saves one PNG per dataset inside its own data directory:
  data_Burger/sample.png
  data_Heat/sample.png
  data_KS/sample.png

Usage:
    python plot_dataset_samples.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utilities3 import MatReader

DATASETS = {
    "Burgers": {
        "path": "data_Burger/burgers_data_R10.mat",
        "out_dir": "data_Burger",
    },
    "Burger_shock": {
        "path": "Burger_shock/burgers_shock_data.mat",
        "out_dir": "Burger_shock",
    },
    "Heat": {
        "path": "data_Heat/heat1d_data_nu0.1_T1.0_R10.mat",
        "out_dir": "data_Heat",
    },
    "Kuramoto-Sivashinsky": {
        "path": "data_KS/ks1d_data_nu1.0_T1.0_R10.mat",
        "out_dir": "data_KS",
    },
}

# Pick a sample with decent amplitude (index 5 avoids edge cases like index 0)
SAMPLE_IDX = 5


def plot_sample(title: str, path: str, out_dir: str):
    if not os.path.exists(path):
        print(f"  [SKIP] {path} non trovato")
        return

    reader = MatReader(path, to_torch=False, to_float=True)
    a = np.array(reader.read_field("a"))  # (n_samples, n_grid)
    u = np.array(reader.read_field("u"))

    idx = min(SAMPLE_IDX, a.shape[0] - 1)
    a0 = a[idx]
    u0 = u[idx]
    n_grid = a0.shape[0]
    x = np.linspace(0, 2 * np.pi, n_grid, endpoint=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    fig.suptitle(title, fontsize=16, fontweight="bold")

    ax = axes[0]
    ax.plot(x, a0, color="#3F6DAA", linewidth=1.4)
    ax.set_title("Initial condition  $u(x, 0)$")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u$")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(x, u0, color="#C54040", linewidth=1.4)
    ax.set_title("Solution at final time  $u(x, T)$")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u$")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "sample.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out_path}")


def main():
    for name, cfg in DATASETS.items():
        print(f"\n{name}:")
        plot_sample(name, cfg["path"], cfg["out_dir"])


if __name__ == "__main__":
    main()
