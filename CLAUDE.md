# CV-FNO Project

Research paper and code for the **Continuous-Variable Quantum Fourier Neural Operator (CV-QFNO)** — a photonic analogue of the classical FNO for solving PDEs.

## Repository Layout

```
CV-FNO/
├── One_dimension/          # 1D experiments (Burgers', heat)
│   ├── models.py           # FNO, QFNO (QNet1d), CV-QFNO (CVNet1d)
│   ├── orthogonal.py       # Ortho_Q and Ortho_CV spectral layers
│   ├── FNO_train.py        # Training script
│   ├── plot_comparison.py  # Loss curves, resolution sweep, spectral maps
│   ├── get_parameters.py   # All hyperparameters (modes, width, paths)
│   └── utilities3.py       # MatReader, LpLoss, etc.
├── Two_dimensions/         # 2D experiments (Navier-Stokes, Darcy)
│   └── models.py           # 2D FNO and quantum variants
└── Continuous__Variable_Quantum_Fourier_Neural_Operator_for_solving_Partial_Differential_Equations/
    ├── sn-article.tex      # Main LaTeX file (inputs introduction, methods, results, conclusion)
    ├── introduction.tex
    ├── methods.tex         # Core theory — edit here for architecture changes
    ├── results.tex         # Experiments and figures
    ├── conclusion.tex
    └── sn-bibliography.bib
```

## Architecture Summary

Three model variants are compared across all benchmarks:

| Model | Spectral weight | Re/Im mixing | Params per mode |
|-------|----------------|--------------|-----------------|
| FNO | $R \in \mathbb{C}^{N_c\times N_c}$ (free) | Cross-mixes Re and Im | $2N_c^2$ |
| QFNO | $W \in O(N_c)$ via RBS pyramid | Same matrix, no cross-mixing | $N_c(N_c-1)/2$ |
| CV-QFNO | $W \in O(N_c)$ via beam-splitter pyramid | Same matrix, no cross-mixing | $N_c(N_c-1)/2$ |

Both quantum variants use the **matrix-exponential parameterisation** (`torch.linalg.matrix_exp` of a skew-symmetric generator) rather than an explicit Givens product, for cleaner PyTorch training.

## Key Equations / Conventions

- Latent matrix: $A \in \mathbb{R}^{N_c \times N_s}$ (channels × spatial points)
- After CV-QFT: $\hat{A} = \sigma'_{x_{r_1}x_{r_2}} + i\,\sigma'_{x_{r_1}p_{r_2}}$ (**plus** sign — both 1D and 2D)
- Orthogonal mixing: same real $W$ applied to Re and Im independently (no cross-coupling)
- Extension to $U(N_c)$: add phase gates (qubit: cRBS; CV: phase shifters) — **not used in current experiments**

## Running Experiments

Edit `One_dimension/get_parameters.py` to set paths, modes, width, epochs. Then:

```bash
cd One_dimension
python FNO_train.py          # trains all three models sequentially
python plot_comparison.py    # generates figures in images/
```

Loss CSVs are written to `loss/<run_name>/seed_N/loss.csv` with columns `epoch_in_phase`, `train_full`, `test_full`.

## Experimental Setup (1D)

### Datasets

| Problem | File | ν | T | Samples | Notes |
|---------|------|---|---|---------|-------|
| Burgers' | `burgers1d_dataset.mat` | 0.1 | — | 1200 | pre-existing |
| Heat | `data_Heat/heat1d_data_nu0.01_T1.0_R10.mat` | **0.01** | 1.0 | 1200 | generated via `generate_heat1d_dataset.py --nu 0.01 --velocity 0` |

**Why ν=0.01 for heat (not 0.1):** with ν=0.1 only 5 Fourier modes survive to T=1 (trivially easy for all models). With ν=0.01, all 12 modes used by the FNO are significant (k=12: 23.7% amplitude), making the operator genuinely non-trivial and exposing FNO's tendency to overfit.

### Hyperparameters

| Parameter | Burger | Heat |
|-----------|--------|------|
| `ntrain` | 200 | 200 |
| `ntest` | 20 | 20 |
| `width` | 64 | 16 |
| `modes` | 12 | 12 |
| `epochs` | 300 | 300 |
| `batch_size` | 10 | 10 |
| `lr` | 1e-3 | 1e-3 |
| `step_size` | 100 | 100 |
| `gamma` | 0.5 | 0.5 |
| `sub` | 2^4=16 | 2^4=16 |
| spatial res `s` | 512 | 512 |

Seeds: 0, 11, 22, 33 (4 runs per model).

### Numerical Results (mean ± std over last 20 epochs, 4 seeds)

**Burgers'**

| Model | Test L2 (mean) | Test L2 (std) | CV% | Log-std at plateau |
|-------|---------------|---------------|-----|--------------------|
| FNO | 2.52e-2 | 1.87e-3 | 7.4% | 0.171 |
| QFNO | 2.97e-2 | 1.26e-3 | 4.2% | 0.102 |
| CV-QFNO | 2.93e-2 | 1.63e-3 | 5.6% | 0.118 |

FNO has the lowest test loss but highest seed-to-seed variance (CV 7.4% vs 4.2% for QFNO). Orthogonal models converge more stably (log-std at plateau ~40% lower).

**Heat (ν=0.01)**

| Model | Train L2 | Test L2 | Ratio test/train | Interpretation |
|-------|----------|---------|-----------------|----------------|
| FNO | 3.16e-2 | 3.27e-2 | **1.035** | overfitting (test > train on all 4 seeds) |
| QFNO | 3.64e-2 | 2.85e-2 | **0.782** | generalises better than it trains |
| CV-QFNO | 3.80e-2 | 3.39e-2 | **0.891** | generalises better than it trains |

Key narrative for the paper: FNO's unconstrained complex weights allow it to fit the training set better (lower train loss) but hurt generalisation (higher test loss). The orthogonal inductive bias of QFNO/CV-QFNO acts as an implicit regulariser aligned with the true operator structure (real diagonal multiplier exp(-ν·k²·T)).

QFNO achieves the best test loss overall (2.85e-2), beating FNO by ~13% despite having fewer parameters.

### Running heat-only retraining

```bash
cd One_dimension
conda activate quantum_env
bash run_multiseed.sh   # PROBLEMS=(--heat) only
```

## Paper Writing Notes

- The paper uses `sn-mathphys-num` Springer Nature style.
- All `\input{}` files are separate: do not merge into `sn-article.tex`.
- Convergence statistics in `results.tex` (Table `tab:convergence`) are mean ± std of `test_full` over the last 20 epochs — extract with stdlib `csv`+`math` (pandas not available).
- `eq:fno_complex_mixing` — canonical reference for FNO's complex cross-mixing.
- `eq:qfno_ortho_mixing` — canonical reference for qubit/CV orthogonal mixing (same W on Re and Im).
- `eq:cv_unitary_mixing` — extension formula for CV with $U(N_c)$ interferometer.
- `eq:crbs` — complex RBS gate definition for qubit $U(N_c)$ extension.
