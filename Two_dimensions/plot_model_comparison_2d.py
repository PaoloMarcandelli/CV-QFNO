"""
Plot di confronto tra i tre modelli 2D (FNO, Q-FNO, CV-FNO).

Supporta due task:
  --task navierstokes  (default): usa navierstokes/ come base
  --task darcyflow               : usa darcyflow/ come base

Output (esempio per navierstokes):
  navierstokes/image/model_comparison_2d/comparison_loss_resolution_navier2d.png
  navierstokes/image/model_comparison_2d/parameter_count_comparison_navier2d.png

Output (esempio per darcyflow):
  darcyflow/image/model_comparison_2d/comparison_loss_resolution_darcy2d.png
  darcyflow/image/model_comparison_2d/parameter_count_comparison_darcy2d.png
"""

import glob
import math
import os
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utilities3 import MatReader, LpLoss
from models import Net2d, QNet2d, CVNet2d      # noqa: F401
from orthogonal import QOrtho, CVOrtho          # noqa: F401
from get_params import get_params

# ================================================================
#  Argomento task
# ================================================================
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--task', choices=['navierstokes', 'darcyflow'],
                     default='navierstokes')
_args, _ = _parser.parse_known_args()
TASK = _args.task

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================================================================
#  Configurazione
# ================================================================
MODEL_ORDER = ["FNO", "Q-FNO", "CV-FNO"]
SEEDS       = [0, 11, 22, 33]

COLORS = {
    "FNO":    "#3F6DAA",   # metallic blue
    "Q-FNO":  "#C57C2C",   # metallic copper
    "CV-FNO": "#5C8A5D",   # metallic green
}

BASE_DIR   = TASK   # 'navierstokes' oppure 'darcyflow'
OUTPUT_DIR = os.path.join(BASE_DIR, "image", "model_comparison_2d")

# Suffisso per i nomi dei file di output
FILE_SUFFIX = "navier2d" if TASK == "navierstokes" else "darcy2d"
TITLE_PREFIX = "Navier-Stokes 2D" if TASK == "navierstokes" else "Darcy Flow 2D"

# Cartelle base per le loss (le sottocartelle seed_* vengono aggiunte da load_multiseed_loss)
LOSS_BASE_DIRS = {
    "FNO":    os.path.join(BASE_DIR, "Loss", "classic_FNO"),
    "Q-FNO":  os.path.join(BASE_DIR, "Loss", "qubit_FNO"),
    "CV-FNO": os.path.join(BASE_DIR, "Loss", "cv_FNO"),
}

# Se vuoi forzare i path modello manualmente, mettili qui (altrimenti autodiscovery con seed 0).
MANUAL_MODEL_PATHS = {"FNO": None, "Q-FNO": None, "CV-FNO": None}


def latest_file(patterns):
    matches = []
    for pattern in patterns:
        matches.extend(glob.glob(pattern))
    matches = [m for m in matches if os.path.isfile(m)]
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


def discover_model_paths():
    """Usa il modello con seed 0 per le valutazioni a risoluzione variabile."""
    return {
        "FNO":    MANUAL_MODEL_PATHS["FNO"]    or latest_file([os.path.join(BASE_DIR, "model", "classic_FNO", "*_seed0")]),
        "Q-FNO":  MANUAL_MODEL_PATHS["Q-FNO"]  or latest_file([os.path.join(BASE_DIR, "model", "qubit_FNO",   "*_seed0")]),
        "CV-FNO": MANUAL_MODEL_PATHS["CV-FNO"] or latest_file([os.path.join(BASE_DIR, "model", "cv_FNO",      "*_seed0")]),
    }


def load_multiseed_loss(base_loss_dir, seeds):
    """
    Legge loss.csv da base_loss_dir/seed_{s}/loss.csv per ogni s in seeds.
    Ritorna (data, epochs_idx) dove data ha shape (n_seeds, n_epochs),
    oppure (None, None) se nessun file trovato.
    """
    arrays     = []
    epochs_idx = None
    for s in seeds:
        csv_path = os.path.join(base_loss_dir, f"seed_{s}", "loss.csv")
        if not os.path.exists(csv_path):
            print(f"  [SKIP] {csv_path} non trovato")
            continue
        df = pd.read_csv(csv_path, index_col=0)
        col = "test_full" if "test_full" in df.columns else df.columns[0]
        arrays.append(df[col].values)
        if epochs_idx is None:
            epochs_idx = df.index.values
    if not arrays:
        return None, None
    return np.stack(arrays, axis=0), epochs_idx   # (n_seeds, n_epochs)


def load_model(path):
    try:
        model = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        model = torch.load(path, map_location=device)
    model.to(device)
    model.eval()
    return model


def get_default_resolutions(full_res, task='navierstokes'):
    if task == 'darcyflow':
        # Definisce i passi di subsampling standard e calcola la risoluzione risultante.
        # Es. full_res=421: step=1→421, step=5→85, step=10→43, step=20→22
        steps = [1, 2, 3, 5]   # → 421, 211, 141, 85
        seen = set()
        vals = []
        for step in steps:
            r = math.ceil(full_res / step)
            if r >= 8 and r not in seen:
                seen.add(r)
                vals.append(r)
        return sorted(vals)
    else:
        candidates = [32, 64, 128, 256, 512, 1024]
        vals = [r for r in candidates if r <= full_res and full_res % r == 0]
        if not vals:
            vals = [full_res]
        return vals


def make_grids(s, n_samples):
    gridx = torch.linspace(0, 1, s, dtype=torch.float).view(1, s, 1, 1).repeat(1, 1, s, 1)
    gridy = torch.linspace(0, 1, s, dtype=torch.float).view(1, 1, s, 1).repeat(1, s, 1, 1)
    return gridx.repeat(n_samples, 1, 1, 1), gridy.repeat(n_samples, 1, 1, 1)


def pick_loss_column(df):
    if "test_full" in df.columns:
        return "test_full"
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        raise ValueError("CSV loss senza colonne numeriche utili.")
    return numeric_cols[0]


myloss = LpLoss(size_average=False)


@torch.no_grad()
def evaluate_ns_at_resolution(model, u_test_full, params, res):
    """Valutazione Navier-Stokes: loop autoregressivo."""
    full_res = int(u_test_full.shape[1])
    sub_r    = full_res // res
    ntest    = int(params.ntest)
    t_in     = int(params.T_in)
    t_out    = int(params.T)
    step     = int(params.step)
    offset   = int(params.offset)

    x_data = u_test_full[:, ::sub_r, ::sub_r, offset : offset + t_in]
    y_data = u_test_full[:, ::sub_r, ::sub_r, offset + t_in : offset + t_in + t_out]

    gridx, gridy = make_grids(res, ntest)
    x_in = torch.cat([gridx, gridy, x_data], dim=-1)

    batch_size = max(1, min(int(getattr(params, "bsize", 1)), ntest))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_in, y_data),
        batch_size=batch_size, shuffle=False)

    total_l2 = 0.0
    for xx, yy in loader:
        xx = xx.to(device)
        yy = yy.to(device)
        bs = xx.size(0)
        gx, gy = make_grids(res, bs)
        gx = gx.to(device)
        gy = gy.to(device)

        pred = None
        for t in range(0, t_out, step):
            y  = yy[..., t : t + step]
            im = model(xx)
            if im.dim() == 3:
                im = im.unsqueeze(-1)
            if im.shape[-1] != y.shape[-1]:
                raise RuntimeError(
                    f"Output model incompatibile: pred={im.shape[-1]} vs target={y.shape[-1]}")
            pred = im if pred is None else torch.cat((pred, im), dim=-1)
            xx = torch.cat([gx, gy, xx[..., 2 + step :], im], dim=-1)

        total_l2 += myloss(pred.reshape(bs, -1), yy.reshape(bs, -1)).item()

    return total_l2 / ntest


@torch.no_grad()
def evaluate_darcy_at_resolution(model, a_test_full, u_test_full, params, res):
    """Valutazione Darcy Flow: forward diretto a -> u."""
    full_res = int(a_test_full.shape[1])
    # Calcola il passo di subsampling corretto: ceil invece di floor
    # Es. full_res=421, res=85 -> step=ceil(421/85)=5, a[::5] da 85 punti
    sub_r = math.ceil(full_res / res)
    ntest = int(params.ntest)

    a_sub = a_test_full[:, ::sub_r, ::sub_r]   # (ntest, ~res, ~res)
    u_sub = u_test_full[:, ::sub_r, ::sub_r]
    # Risoluzione effettiva dopo slicing (può differire di 1 da res)
    res = a_sub.shape[1]

    gridx, gridy = make_grids(res, ntest)
    x_in = torch.cat([gridx, gridy, a_sub.unsqueeze(-1)], dim=-1)   # (ntest, res, res, 3)
    y_tgt = u_sub.unsqueeze(-1)                                       # (ntest, res, res, 1)

    batch_size = max(1, min(int(getattr(params, "bsize", 1)), ntest))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_in, y_tgt),
        batch_size=batch_size, shuffle=False)

    total_l2 = 0.0
    for xx, yy in loader:
        xx = xx.to(device)
        yy = yy.to(device)
        bs = xx.size(0)
        pred = model(xx)   # (bs, res, res, 1)
        total_l2 += myloss(pred.reshape(bs, -1), yy.reshape(bs, -1)).item()

    return total_l2 / ntest


def main():
    params = get_params()
    ntest  = int(params.ntest)

    # ================================================================
    #  Path modello (autodiscovery, seed 0 per valutazione risoluzione)
    # ================================================================
    model_paths = discover_model_paths()

    print(f"Task: {TASK}  |  Base dir: {BASE_DIR}/")
    print("\nPath modelli trovati (seed 0):")
    for name in MODEL_ORDER:
        print(f"  {name:6s} -> {model_paths[name]}")

    print("\nCartelle loss base (seed_* sottocartelle):")
    for name in MODEL_ORDER:
        print(f"  {name:6s} -> {LOSS_BASE_DIRS[name]}")

    # ================================================================
    #  Conteggio parametri
    # ================================================================
    in_ch = 3 if TASK == 'darcyflow' else int(params.T_in) + 2
    param_counts = {
        "FNO":    sum(p.numel() for p in Net2d(params.modes,  params.width, in_channels=in_ch).parameters()),
        "Q-FNO":  sum(p.numel() for p in QNet2d(params.modes, params.width, in_channels=in_ch).parameters()),
        "CV-FNO": sum(p.numel() for p in CVNet2d(params.modes, params.width, in_channels=in_ch).parameters()),
    }

    # ================================================================
    #  Caricamento dati
    # ================================================================
    if TASK == 'navierstokes':
        data_path = f"ns_data_{params.nu}.mat"
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset non trovato: {data_path}")
        print(f"\nCaricamento dati NS da {data_path} ...")
        reader = MatReader(data_path)
        u_full = reader.read_field("u")
        if u_full.dim() != 4:
            raise ValueError(f"Shape attesa (N,S,S,T). Trovato: {tuple(u_full.shape)}")
        if ntest > u_full.shape[0]:
            raise ValueError(f"ntest={ntest} > campioni={u_full.shape[0]}")
        u_test_full  = u_full[-ntest:]
        full_res     = int(u_test_full.shape[1])
        resolutions  = get_default_resolutions(full_res, task=TASK)

    else:  # darcyflow
        darcy_files = sorted(glob.glob('darcy_2d*.mat'), key=os.path.getmtime, reverse=True)
        if not darcy_files:
            raise FileNotFoundError("Nessun file darcy_2d*.mat trovato.")
        data_path = darcy_files[0]
        print(f"\nCaricamento dati Darcy da {data_path} ...")
        reader = MatReader(data_path)
        a_full = reader.read_field("coeff")   # (N, s, s)
        u_full = reader.read_field("sol")
        if ntest > a_full.shape[0]:
            raise ValueError(f"ntest={ntest} > campioni={a_full.shape[0]}")
        a_test_full = a_full[-ntest:]
        u_test_full = u_full[-ntest:]
        full_res    = int(a_test_full.shape[1])
        resolutions = get_default_resolutions(full_res, task=TASK)

    print(f"Risoluzione piena: {full_res}  |  Risoluzioni di test: {resolutions}")

    # ================================================================
    #  Valutazione modelli vs risoluzione
    # ================================================================
    results = {}
    for name in MODEL_ORDER:
        model_path = model_paths[name]
        if not model_path or not os.path.exists(model_path):
            print(f"  [SKIP model] {name}: path non trovato")
            continue
        try:
            print(f"\nCaricamento {name} da {model_path} ...")
            model = load_model(model_path)
        except Exception as exc:
            print(f"  [SKIP model] {name}: errore caricamento -> {exc}")
            continue

        l2_list = []
        failed  = False
        for res in resolutions:
            try:
                if TASK == 'navierstokes':
                    l2 = evaluate_ns_at_resolution(model, u_test_full, params, res)
                else:
                    l2 = evaluate_darcy_at_resolution(model, a_test_full, u_test_full, params, res)
                l2_list.append(l2)
                print(f"  res={res:4d} (sub={full_res // res}) -> L2={l2:.4e}")
            except Exception as exc:
                print(f"  [SKIP eval] {name} @ res={res}: {exc}")
                failed = True
                break

        if not failed and l2_list:
            results[name] = l2_list

    # ================================================================
    #  Plot
    # ================================================================
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    plt.rcParams.update({
        "font.size":        14,
        "axes.titlesize":   20,
        "axes.labelsize":   18,
        "legend.fontsize":  13,
        "xtick.labelsize":  13,
        "ytick.labelsize":  13,
    })

    # ----- Figura 1: Loss + Resolution -----
    fig1, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    # fig1.suptitle(TITLE_PREFIX, fontsize=23, fontweight="bold", y=1.02)

    # Panel 1: Loss curves — mean ± 1σ band in log space across seeds
    ax = axes[0]
    for name in MODEL_ORDER:
        data, epochs_idx = load_multiseed_loss(LOSS_BASE_DIRS[name], SEEDS)
        if data is None:
            print(f"  [SKIP loss] nessun CSV trovato per {name}")
            continue

        log_data = np.log(np.maximum(data, 1e-30))   # (n_seeds, n_epochs)
        log_mean = log_data.mean(axis=0)
        log_std  = log_data.std(axis=0)

        mean_vals = np.exp(log_mean)
        lower     = np.exp(log_mean - log_std)
        upper     = np.exp(log_mean + log_std)

        color = COLORS[name]
        ax.semilogy(epochs_idx, mean_vals, label=name, color=color, linewidth=2.5)
        ax.fill_between(epochs_idx, lower, upper, color=color, alpha=0.18)

    ax.set_xlabel("Epochs")
    ax.set_ylabel(r"$L_2$ Loss")
    ax.grid(True, alpha=0.30)

    # Panel 2: L2 vs Resolution
    ax = axes[1]
    res_labels = [f"$2^{{{int(np.log2(r))}}}$" if (r & (r - 1) == 0) else str(r)
                  for r in resolutions]
    for name in MODEL_ORDER:
        if name not in results:
            continue
        ax.semilogy(resolutions, results[name], "o-",
                    label=name, color=COLORS[name], markersize=6, linewidth=2.5)

    ax.set_xticks(resolutions)
    ax.set_xticklabels(res_labels)
    ax.set_xlabel("Spatial Resolution")
    ax.set_ylabel(r"$L_2$ Loss")
    ax.grid(True, alpha=0.30)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0,
              handlelength=1.5, markerscale=0, numpoints=1)

    fig1.tight_layout()
    out1 = os.path.join(OUTPUT_DIR, f"comparison_loss_resolution_{FILE_SUFFIX}.png")
    fig1.savefig(out1, dpi=180, bbox_inches="tight")
    plt.close(fig1)
    print(f"\nSalvato -> {out1}")

    # ----- Figura 2: Parameter count -----
    fig2, ax = plt.subplots(figsize=(8, 5))
    fig2.suptitle(f"{TITLE_PREFIX} - Model Size", fontsize=23, fontweight="bold", y=1.02)

    labels = MODEL_ORDER
    values = [param_counts[name] for name in labels]
    colors = [COLORS[name] for name in labels]
    bars   = ax.bar(labels, values, width=0.62, color=colors, edgecolor="#2E2E2E", linewidth=0.8)

    ax.set_ylabel("Number of Parameters")
    ax.grid(axis="y", alpha=0.3)
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
    ax.yaxis.get_offset_text().set_fontsize(12)

    ymax = max(values) if values else 0
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                value + 0.01 * ymax if ymax > 0 else value,
                f"{value/1e3:.1f}k",
                ha="center", va="bottom", fontsize=11)

    fig2.tight_layout()
    out2 = os.path.join(OUTPUT_DIR, f"parameter_count_comparison_{FILE_SUFFIX}.png")
    fig2.savefig(out2, dpi=180, bbox_inches="tight")
    plt.close(fig2)
    print(f"Salvato -> {out2}")


if __name__ == "__main__":
    main()
