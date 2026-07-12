# CV-QFNO — Continuous-Variable Quantum Fourier Neural Operator

Code and paper for:

> P. Marcandelli, S. Mariani, M. Siena, S. Markidis, "Continuous-Variable Quantum Fourier Neural Operator for Solving Partial Differential Equations," *Entropy*, 28(7):737, 2026. https://doi.org/10.3390/e28070737

This repository implements and benchmarks three variants of the **Fourier Neural Operator (FNO)** for solving PDEs:

| Model | Spectral weight | Re/Im mixing | Params per mode |
|-------|-----------------|---------------|------------------|
| **FNO** (classical) | $R \in \mathbb{C}^{N_c\times N_c}$, free | cross-mixes Re and Im | $2N_c^2$ |
| **QFNO** (qubit) | $W \in O(N_c)$ via RBS pyramid | same matrix on Re and Im, no cross-mixing | $N_c(N_c-1)/2$ |
| **CV-QFNO** (photonic) | $W \in O(N_c)$ via beam-splitter pyramid | same matrix on Re and Im, no cross-mixing | $N_c(N_c-1)/2$ |

The two quantum variants replace the FNO's free complex spectral weight with an orthogonal matrix, implemented either through a discrete-variable Givens/RBS circuit (QFNO) or a continuous-variable beam-splitter interferometer (CV-QFNO), both parameterised via `torch.linalg.matrix_exp` of a skew-symmetric generator for easy gradient-based training.

This README is a from-scratch, step-by-step guide to installing the environment, generating the datasets, training all three models, and reproducing the figures/tables of the paper. It assumes no prior familiarity with the codebase.

---

## 1. Repository layout

```
CV-FNO/
├── One_dimension/                      # 1D experiments (Burgers', heat, Kuramoto-Sivashinsky)
│   ├── models.py                       # Net1d (FNO), QNet1d (QFNO), CVNet1d (CV-QFNO)
│   ├── orthogonal.py                   # Ortho_Q / Ortho_CV spectral mixing layers
│   ├── get_parameters.py               # Single source of truth for hyperparameters + paths
│   ├── FNO_train.py                    # Unified training script for all 3 models
│   ├── generate_burger1d_dataset.py    # Generates the Burgers' dataset
│   ├── generate_heat1d_dataset.py      # Generates the heat-equation dataset
│   ├── generate_ks1d_dataset.py        # Generates the Kuramoto-Sivashinsky dataset
│   ├── plot_comparison.py              # Loss curves, resolution sweep, parameter counts
│   ├── run_multiseed.sh                # Runs all models × all problems × 4 seeds
│   ├── data_Burger/, data_Heat/, data_KS/  # Generated .mat datasets
│   ├── model/                          # Saved trained models (torch.save)
│   ├── loss/                           # Per-run loss.csv history
│   └── images/                         # Generated figures
├── Two_dimensions/                     # 2D experiments (Navier-Stokes, Darcy flow)
│   ├── models.py                       # Net2d, QNet2d, CVNet2d
│   ├── orthogonal.py                   # 2D spectral mixing layers
│   ├── get_params.py                   # Hyperparameters (CLI-overridable)
│   ├── train2d_FNO.py                  # Unified training script for all 3 models
│   ├── darcy_2d.py                     # Generates the Darcy-flow dataset
│   ├── ns_2d.py                        # Generates the Navier-Stokes dataset
│   ├── plot_model_comparison_2d.py     # Comparison plots
│   ├── run_multiseed_2d.sh             # Runs all models × both tasks × 4 seeds
│   ├── navierstokes/, darcyflow/       # Loss/model/image output folders
│   └── *.mat                           # Generated datasets (large files, see §4.2)
└── Continuous__Variable_Quantum_Fourier_Neural_Operator_.../  # LaTeX source of the paper
```

---

## 2. Requirements

- Linux or WSL2 (tested), Python 3.9
- A CUDA-capable GPU is strongly recommended (training runs on CPU too, but the 2D Navier-Stokes dataset generation and training are slow without one)
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda

Core Python dependencies (versions used to produce the paper's results):

| Package | Version |
|---|---|
| `torch` | 2.6.0 (+cu126 for CUDA 12.6) |
| `numpy` | 2.0.1 |
| `scipy` | 1.13.1 |
| `pandas` | 2.3.3 |
| `matplotlib` | 3.9.3 |
| `h5py` | 3.12.1 |
| `scikit-learn` | 1.5.2 |

Any reasonably recent version of these packages should work; the pinned versions above are just what was validated.

---

## 3. Installation

```bash
# 1. Clone the repository
git clone <this-repo-url> CV-FNO
cd CV-FNO

# 2. Create and activate a dedicated conda environment
conda create -n quantum_env python=3.9 -y
conda activate quantum_env

# 3. Install PyTorch (pick the command matching your CUDA version from
#    https://pytorch.org/get-started/locally/ — CPU-only also works)
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 4. Install the remaining dependencies
pip install numpy scipy pandas matplotlib h5py scikit-learn
```

Verify the install:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 4. Datasets

### 4.1 One-dimensional problems

Two datasets are used in the paper (Burgers' and heat); a Kuramoto-Sivashinsky generator is also provided for completeness.

```bash
cd One_dimension

# Burgers' equation (nu = 0.1), 1200 trajectories at 8192 grid points
python generate_burger1d_dataset.py --Ns 1200 --nu 0.1 --out data_Burger/burgers1d_dataset

# Heat equation (nu = 0.01 — chosen so all 12 retained Fourier modes are
# still significant at T=1; see "Why nu=0.01" note below)
python generate_heat1d_dataset.py --n-samples 1200 --nu 0.01 --velocity 0 --t-final 1.0

# (optional) Kuramoto-Sivashinsky
python generate_ks1d_dataset.py --n-samples 1200
```

> **Why ν = 0.01 for heat, not ν = 0.1?** With ν = 0.1 only 5 Fourier modes survive to T = 1, which is trivially easy for all three models. With ν = 0.01, all 12 modes retained by the FNO remain significant (mode k=12 carries 23.7% amplitude), making the operator genuinely non-trivial and exposing the classical FNO's tendency to overfit relative to the orthogonal-weight models.

Each generator writes a `.mat` file with fields `a` (initial condition) and `u` (solution at time T), read by `utilities3.MatReader`.

### 4.2 Two-dimensional problems

```bash
cd Two_dimensions

# Darcy flow: 500 samples on a 421x421 grid (this took ~hours on CPU; a GPU
# is not required here since the solver uses sparse linear algebra)
python darcy_2d.py --N 500 --s 421

# Navier-Stokes: fixed at N=30 samples on a 256x256 grid, viscosity 1e-3
# (edit N, s, visc directly in ns_2d.py if you need different settings)
# Runs much faster on GPU (uses torch.fft internally).
python ns_2d.py
```

These produce `darcy_2d_N500_s421.mat` and `ns_data_0.001.mat` respectively, both several hundred MB. If you already have these files (e.g. shared by a collaborator), just drop them into `Two_dimensions/` and skip this step.

---

## 5. Running the 1D experiments

All 1D hyperparameters (dataset path, `ntrain`/`ntest`, `width`, `modes`, `epochs`, learning rate, ...) live in a single file, `One_dimension/get_parameters.py`, and are selected by passing one of `--burger` / `--heat` / `--kuramoto` / `--burger-shock` on the command line (default: `--burger`). Edit that file directly if you want to change any hyperparameter permanently.

### 5.1 Train a single model

```bash
cd One_dimension

# Classical FNO on Burgers', seed 0
python FNO_train.py --model classical --burger --seed 0

# Qubit QFNO on heat equation, seed 0
python FNO_train.py --model qubit --heat --seed 0

# CV-QFNO (photonic) on heat equation, seed 0
python FNO_train.py --model cv --heat --seed 0
```

Each run:
1. loads/subsamples the dataset selected by the problem flag,
2. trains for `epochs` (default 300) epochs with Adam + StepLR,
3. writes the per-epoch train/test L2 loss to `loss/<run_name>/seed_<N>/loss.csv`,
4. saves the trained model to `model/<run_name>_seed<N>`,
5. saves a prediction-vs-ground-truth figure to `images/<Problem>/`.

### 5.2 Train everything (paper reproduction)

```bash
cd One_dimension
bash run_multiseed.sh
```

This loops over all 3 models × {Burgers', heat} × 4 seeds (`0 11 22 33`), exactly reproducing the runs behind the paper's tables. Expect this to take a while (300 epochs × 24 runs); comment out problems/models/seeds inside `run_multiseed.sh` if you only need a subset.

### 5.3 Generate comparison figures

```bash
cd One_dimension
python plot_comparison.py --burger   # loss curves, resolution sweep, parameter counts
python plot_comparison.py --heat
```

This reads the saved models/losses (seed 0 by default for resolution/spectral plots, since those are seed-invariant) and writes figures to `images/<Problem>/`.

---

## 6. Running the 2D experiments

Hyperparameters for 2D live in `Two_dimensions/get_params.py` and are all CLI-overridable flags of `train2d_FNO.py` (unlike the 1D case, there is no separate "edit a file" step — pass the values you want directly).

### 6.1 Train a single model

```bash
cd Two_dimensions

# Classical FNO on Navier-Stokes, seed 0 (paper settings)
python train2d_FNO.py classical --task navierstokes --seed 0 \
    --ntrain 25 --ntest 5 --epochs 100 --width 20 --modes 12 --bsize 5

# CV-QFNO on Darcy flow, seed 0 (paper settings)
python train2d_FNO.py cv --task darcyflow --seed 0 \
    --ntrain 400 --ntest 50 --epochs 150 --width 40 --modes 12 --bsize 5 --sub 5
```

### 6.2 Train everything (paper reproduction)

```bash
cd Two_dimensions
bash run_multiseed_2d.sh                        # Navier-Stokes only
bash run_multiseed_2d.sh navierstokes darcyflow  # both tasks
```

This runs all 3 models × selected task(s) × 4 seeds with the exact hyperparameters used in the paper (hardcoded inside the script — see the comments there for why, e.g., `DARCY_BSIZE=5` rather than `20`, to preserve the number of gradient steps per epoch).

Outputs land in `Two_dimensions/navierstokes/{Loss,model,image}` and `Two_dimensions/darcyflow/{Loss,model,image}`.

### 6.3 Generate comparison figures

```bash
cd Two_dimensions
python plot_model_comparison_2d.py --task navierstokes
python plot_model_comparison_2d.py --task darcyflow
```

---

## 7. Reproducing the paper's numbers

The convergence statistics quoted in the paper (`results.tex`, Table `tab:convergence`) are the mean ± std of the `test_full` column of `loss.csv` over the **last 20 epochs**, across the 4 seeds. A minimal reproduction snippet:

```python
import csv, math, glob

def last20_mean_std(run_glob):
    vals = []
    for path in glob.glob(run_glob):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        vals.append(sum(float(r["test_full"]) for r in rows[-20:]) / 20)
    mean = sum(vals) / len(vals)
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
    return mean, std

print(last20_mean_std("loss/Superv_Heat1d_200_Adam_ep300_visc0.01_m12_w16/seed_*/loss.csv"))
```

(`pandas` is not used here on purpose — see `CLAUDE.md` for the project convention.)

---

## 8. Citation

If you use this code, please cite:

```bibtex
@Article{e28070737,
  AUTHOR = {Marcandelli, Paolo and Mariani, Stefano and Siena, Martina and Markidis, Stefano},
  TITLE = {Continuous-Variable Quantum Fourier Neural Operator for Solving Partial Differential Equations},
  JOURNAL = {Entropy},
  VOLUME = {28},
  YEAR = {2026},
  NUMBER = {7},
  ARTICLE-NUMBER = {737},
  URL = {https://www.mdpi.com/1099-4300/28/7/737},
  ISSN = {1099-4300},
  DOI = {10.3390/e28070737}
}
```
