"""
Plot di confronto tra i tre modelli (Classical, Qubits, CV):
  1) Loss curves (dal CSV di training)
  2) L2 relativo vs risoluzione (2^9, 2^10, 2^11, 2^12, 2^13)
  3) Numero di parametri (bar chart)
"""

import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# ---- imports del progetto ----
from utilities3 import MatReader, LpLoss
from models import Net1d, QNet1d, CVNet1d          # noqa: F401 (servono a torch.load)
from orthogonal import (Ortho_Q,  # noqa: F401
                        Ortho_CV)     # noqa: F401
import get_parameters as params

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================================================================
#  Configurazione
# ================================================================
RESOLUTIONS = [2**9, 2**10, 2**11, 2**12, 2**13]   # 512 .. 8192
BATCH_SIZE  = params.batch_size

MODEL_ORDER = ["FNO", "Q-FNO", "CV-FNO"]
SEEDS = [0, 11, 22, 33]

# Modelli salvati — usa seed 0 per resolution/spectral plots (invarianti al seed)
MODELS = {
    "FNO":    params.model_classical + "_seed0",
    "Q-FNO":  params.model_qubits    + "_seed0",
    "CV-FNO": params.model_cv        + "_seed0",
}

# Loss CSV base dirs (le sottocartelle seed_* vengono lette da load_multiseed_loss)
LOSS_DIRS = {
    "FNO":    params.loss_classical,
    "Q-FNO":  params.loss_qubits,
    "CV-FNO": params.loss_cv,
}

COLORS = {
    "FNO":    "#3F6DAA",   # metallic blue
    "Q-FNO":  "#C57C2C",   # metallic orange / copper
    "CV-FNO": "#5C8A5D",   # metallic green
}

# ================================================================
#  Conteggio parametri
# ================================================================
PARAM_COUNTS = {
    "FNO":    sum(p.numel() for p in Net1d(params.modes, params.width).parameters()),
    "Q-FNO":  sum(p.numel() for p in QNet1d(params.modes, params.width).parameters()),
    "CV-FNO": sum(p.numel() for p in CVNet1d(params.modes, params.width).parameters()),
}

OUTPUT_DIR = params.image_dir

# ================================================================
#  Caricamento dati a risoluzione piena
# ================================================================
print("Caricamento dati...")
reader = MatReader(params.data_path)
x_full = reader.read_field('a')   # (N_samples, 8192)
y_full = reader.read_field('u')   # (N_samples, 8192)

x_test_full = x_full[-params.ntest:]
y_test_full = y_full[-params.ntest:]

# ================================================================
#  Funzione di valutazione a una data risoluzione
#  (identica al loop di test nel training)
# ================================================================
myloss = LpLoss(size_average=False)

@torch.no_grad()
def evaluate_at_resolution(model, res):
    """Valuta il modello a risoluzione `res` e ritorna L2 relativo medio."""
    sub_r = params.full_res // res
    s = res

    x_data = x_test_full[:, ::sub_r]                           # (ntest, s)
    y_data = y_test_full[:, ::sub_r]                           # (ntest, s)

    # Costruisci input: [u0(x), x]  (ntest, s, 2)
    grid = torch.tensor(
        np.linspace(0, 2 * np.pi, s).reshape(1, s, 1),
        dtype=torch.float,
    )
    x_in = torch.cat([
        x_data.reshape(params.ntest, s, 1),
        grid.repeat(params.ntest, 1, 1),
    ], dim=2)

    # DataLoader identico a quello del training
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_in, y_data),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model.eval()
    total_l2 = 0.0
    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        bs = x.size(0)
        out = model(x)
        total_l2 += myloss(out.view(bs, -1), y.view(bs, -1)).item()

    return total_l2 / params.ntest


# ================================================================
#  Carica modelli e valuta
# ================================================================
results = {}

for name in MODEL_ORDER:
    path = MODELS[name]
    if not os.path.exists(path):
        print(f"  [SKIP] {name}: file {path} non trovato")
        continue

    print(f"\nCaricamento {name} da {path} ...")
    model = torch.load(path, map_location=device, weights_only=False)
    model.to(device)
    model.eval()

    l2_list = []
    for res in RESOLUTIONS:
        l2 = evaluate_at_resolution(model, res)
        l2_list.append(l2)
        print(f"  res={res:5d}  (sub={params.full_res//res})  ->  L2 = {l2:.4e}")

    results[name] = l2_list

# ================================================================
#  Helper: carica loss da tutte le cartelle seed
# ================================================================
def load_multiseed_loss(base_loss_dir, seeds):
    """
    Legge loss.csv da base_loss_dir/seed_{s}/loss.csv per ogni s in seeds.
    Ritorna (data, epochs_idx) dove data ha shape (n_seeds, n_epochs),
    oppure (None, None) se nessun file è trovato.
    """
    arrays = []
    epochs_idx = None
    for s in seeds:
        csv_path = os.path.join(base_loss_dir, f"seed_{s}", "loss.csv")
        if not os.path.exists(csv_path):
            print(f"  [SKIP] {csv_path} non trovato")
            continue
        df = pd.read_csv(csv_path, index_col=0)
        arrays.append(df["test_full"].values)
        if epochs_idx is None:
            epochs_idx = df.index.values
    if not arrays:
        return None, None
    return np.stack(arrays, axis=0), epochs_idx   # (n_seeds, n_epochs)

# ================================================================
#  PLOT
# ================================================================
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size":        14,
    "axes.titlesize":   22,
    "axes.labelsize":   20,
    "legend.fontsize":  15,
    "xtick.labelsize":  15,
    "ytick.labelsize":  15,
})

# ----- Figura 1: Loss + Resolution (2 pannelli) -----
fig1, axes = plt.subplots(1, 2, figsize=(15, 5.5))
fig1.suptitle(f"{params.problem_label} 1D", fontsize=24, fontweight="bold", y=1.01)

# Panel 1: Loss curves — mean ± 1σ band across seeds (in log space)
ax = axes[0]
for name in MODEL_ORDER:
    data, epochs_idx = load_multiseed_loss(LOSS_DIRS[name], SEEDS)
    if data is None:
        print(f"  [SKIP loss] nessun CSV trovato per {name}")
        continue

    # ±1σ in log space → banda simmetrica su asse log-y
    log_data = np.log(np.maximum(data, 1e-30))   # (n_seeds, n_epochs)
    log_mean = log_data.mean(axis=0)
    log_std  = log_data.std(axis=0)

    mean_vals = np.exp(log_mean)
    lower     = np.exp(log_mean - log_std)
    upper     = np.exp(log_mean + log_std)

    color = COLORS[name]
    ax.semilogy(epochs_idx, mean_vals, label=name, color=color, linewidth=2.6)
    ax.fill_between(epochs_idx, lower, upper, color=color, alpha=0.18)

ax.set_xlabel("Epochs")
ax.set_ylabel(r"$L_2$ Loss")
ax.legend()
ax.grid(True, alpha=0.28)

# Panel 2: L2 vs risoluzione
ax = axes[1]
res_labels = [f"$2^{{{int(np.log2(r))}}}$" for r in RESOLUTIONS]

for name in MODEL_ORDER:
    if name not in results:
        continue
    ax.semilogy(RESOLUTIONS, results[name], "o-", label=name, color=COLORS[name],
                markersize=7, linewidth=2.6)

ax.set_xticks(RESOLUTIONS)
ax.set_xticklabels(res_labels)
ax.set_xlabel("Resolution")
ax.set_ylabel(r"$L_2$ Loss")
ax.legend()
ax.grid(True, alpha=0.28)

fig1.tight_layout()
out1 = os.path.join(OUTPUT_DIR, "comparison_loss_resolution.png")
fig1.savefig(out1, dpi=180, bbox_inches="tight")
plt.close(fig1)
print(f"\nSalvato -> {out1}")

# ----- Figura 2: Parameter count (separata) -----
fig2, ax = plt.subplots(figsize=(8, 5))
fig2.suptitle(f"{params.problem_label} 1D - Model Size", fontsize=24, fontweight="bold", y=1.01)

labels = [name for name in MODEL_ORDER]
values = [PARAM_COUNTS[name] for name in MODEL_ORDER]
colors = [COLORS[name] for name in MODEL_ORDER]

bars = ax.bar(labels, values, width=0.6, color=colors, edgecolor="#2E2E2E", linewidth=0.8)
ax.set_ylabel("Number of Parameters")
ax.grid(axis="y", alpha=0.3)
ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
ax.yaxis.get_offset_text().set_fontsize(13)

ymax = max(values) if values else 0
for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.01 * ymax if ymax > 0 else value,
        f"{value/1e3:.1f}k",
        ha="center",
        va="bottom",
        fontsize=12,
    )

fig2.tight_layout()
out2 = os.path.join(OUTPUT_DIR, "parameter_count_comparison.png")
fig2.savefig(out2, dpi=180, bbox_inches="tight")
plt.close(fig2)
print(f"Salvato -> {out2}")

# ================================================================
#  Figura 3: Attivazioni spettrali — |Z'| dopo il layer dei pesi
#
#  Strategia: register_forward_hook sui 4 layer spettrali (conv0..3).
#  Il hook cattura l'output reale del layer, poi ricostruisce out_ft
#  con rfft — è esatto perché rfft(irfft(out_ft, n=N), n=N) == out_ft.
#  Si media su batch e sui 4 layer per ottenere (channels, K).
# ================================================================
@torch.no_grad()
def get_spectral_activations(model, x_batch, conv_layers):
    """
    Ritorna |out_ft| (magnitudine Fourier) mediato su batch e layer.
    Shape: (channels, K)  con K = s//2 + 1.
    """
    captured = []

    def hook_fn(_module, _inp, out):
        # out: (B, C, N) reale — uscita del layer spettrale
        N = out.shape[-1]
        ft = torch.fft.rfft(out.float(), n=N, dim=-1, norm="ortho")  # (B, C, K)
        captured.append(ft.abs().mean(dim=0).cpu())                    # (C, K)

    handles = [layer.register_forward_hook(hook_fn) for layer in conv_layers]
    _ = model(x_batch)
    for h in handles:
        h.remove()

    # Stack (n_layers, C, K) → media sui layer → (C, K)
    return torch.stack(captured, dim=0).mean(dim=0).numpy()


print("\nAnalisi attivazioni spettrali...")

# Input a risoluzione di training (s=512)
sub_r   = params.full_res // params.s
x_data_sp = x_test_full[:, ::sub_r]          # (ntest, s)
s_tr    = params.s
grid_tr = torch.tensor(
    np.linspace(0, 2 * np.pi, s_tr).reshape(1, s_tr, 1),
    dtype=torch.float,
)
x_spectral = torch.cat([
    x_data_sp.reshape(params.ntest, s_tr, 1),
    grid_tr.repeat(params.ntest, 1, 1),
], dim=2).to(device)   # (ntest, s, 2)

spectral_maps = {}

for name in MODEL_ORDER:
    path = MODELS[name]
    if not os.path.exists(path):
        print(f"  [SKIP] {name}: file non trovato")
        continue
    print(f"  Caricamento {name} per analisi spettrale...")
    model = torch.load(path, map_location=device, weights_only=False)
    model.eval()
    # I 4 layer spettrali vivono dentro model.conv1 (SimpleBlock1d)
    block = model.conv1
    conv_layers = [block.conv0, block.conv1, block.conv2, block.conv3]
    smap = get_spectral_activations(model, x_spectral, conv_layers)
    spectral_maps[name] = smap   # (width, K)
    print(f"    shape={smap.shape}  max={smap.max():.4f}")

# ----- Figura 3: heatmap -----
fig3, axes = plt.subplots(1, 3, figsize=(18, 5.5))
fig3.suptitle(
    rf"{params.problem_label} 1D — Spectral Activations $|\hat{{Z}}'_k|$  "
    "(averaged over batch & layers)",
    fontsize=16, fontweight="bold",
)

eps = 1e-10  # evita log(0)

for i, name in enumerate(MODEL_ORDER):
    ax = axes[i]
    if name not in spectral_maps:
        ax.axis("off")
        continue

    smap = spectral_maps[name]    # (C, K)

    # Log-normalizzazione: evidenzia sia modi dominanti che deboli
    peak = float(smap.max())
    vmin = max(peak * 1e-4, eps)  # 4 decadi sotto il picco
    vmax = peak + eps

    im = ax.imshow(
        smap + eps,
        aspect="auto",
        origin="lower",
        cmap="inferno",
        interpolation="nearest",
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )
    ax.set_title(name, color=COLORS[name], fontsize=16, fontweight="bold")
    ax.set_xlabel("Fourier Mode $k$", fontsize=13)
    ax.set_ylabel("Channel", fontsize=13)

    # Linea tratteggiata al cutoff dei modi per FNO / Q-FNO
    if name in ("FNO", "Q-FNO"):
        ax.axvline(x=params.modes - 0.5, color="cyan", linewidth=1.8,
                   linestyle="--", label=f"cutoff $m={params.modes}$")
        ax.legend(fontsize=10, loc="upper right")

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label=r"$|\hat{Z}'_k|$ (log)")

fig3.tight_layout()
out3 = os.path.join(OUTPUT_DIR, "spectral_modes_comparison.png")
fig3.savefig(out3, dpi=180, bbox_inches="tight")
plt.close(fig3)
print(f"Salvato -> {out3}")
