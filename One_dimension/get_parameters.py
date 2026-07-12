# get_parameters.py
# Parametri condivisi tra tutti gli script FNO (Classical, Qubits, CV).

import argparse
import os
import sys


def _select_problem(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--burger",       action="store_true")
    parser.add_argument("--burger-shock", action="store_true", dest="burger_shock")
    parser.add_argument("--heat",         action="store_true")
    parser.add_argument("--kuramoto",     action="store_true")
    args, _ = parser.parse_known_args(argv)

    chosen = [name for name, flag in [("burger",       args.burger),
                                       ("burger_shock", args.burger_shock),
                                       ("heat",         args.heat),
                                       ("kuramoto",     args.kuramoto)] if flag]
    if len(chosen) > 1:
        raise ValueError(f"Usa solo una flag tra --burger, --burger-shock, --heat, --kuramoto (ricevute: {chosen}).")
    if chosen:
        return chosen[0]
    return "burger"


_LABELS = {"burger": "Burger", "burger_shock": "BurgerShock", "heat": "Heat", "kuramoto": "KS"}

problem = _select_problem(sys.argv[1:])
problem_label = _LABELS[problem]

# ---- Dati ----
DATA_PATHS = {
    "burger":       "data_Burger/burgers1d_dataset.mat",
    "burger_shock": "Burger_shock/burgers_shock_data.mat",
    "heat":         "data_Heat/heat1d_data_nu0.01_T1.0_R10.mat"
}
data_path = DATA_PATHS[problem]

full_res = 2**13           # 8192 punti nel dataset originale
ntrain = 200
ntest = 20
_NUS = {"burger": 0.1, "burger_shock": 0.1, "heat": 0.01, "kuramoto": 1.0}
nu = _NUS[problem]

# ---- Griglia ----
sub = 2**4                 # subsampling rate
s = full_res // sub        # risoluzione spaziale = 512

# ---- Training ----
batch_size = 10
learning_rate = 0.001
epochs = 300
step_size = 100
gamma = 0.5

# ---- Architettura ----
_WIDTHS = {"burger": 64, "burger_shock": 64, "heat": 16, "kuramoto": 16}
width = _WIDTHS[problem]
modes = 12                # modi Fourier (Classical, Qubits)

# ---- Path dei modelli salvati ----
eq_tag = f"{problem_label}1d"
path_classical = f"Superv_{eq_tag}_{ntrain}_Adam_ep{epochs}_visc{nu}_m{modes}_w{width}"
path_qubits = f"Qubit_{eq_tag}_{ntrain}_Adam_ep{epochs}_visc{nu}_m{modes}_w{width}"
path_cv = f"CVmode_{eq_tag}_{ntrain}_Adam_ep{epochs}_visc{nu}_K{modes}_w{width}"

model_classical = os.path.join("model", path_classical)
model_qubits = os.path.join("model", path_qubits)
model_cv = os.path.join("model", path_cv)

loss_classical = os.path.join("loss", path_classical)
loss_qubits = os.path.join("loss", path_qubits)
loss_cv = os.path.join("loss", path_cv)

# ---- Path immagini ----
images_root = "images"
image_dir = os.path.join(images_root, problem_label)
