"""
Unified FNO training script.

Usage:
  python FNO_train.py --model classical [--burger|--heat|--kuramoto|--burger-shock]
  python FNO_train.py --model qubit    [--burger|--heat|--kuramoto|--burger-shock]
  python FNO_train.py --model cv       [--burger|--heat|--kuramoto|--burger-shock]

Defaults: --model classical  --burger
"""

import argparse
import numpy as np
import os
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")

from timeit import default_timer
from utilities3 import *

# ------------------------------------------------------------------ #
#  Parse --model and --seed                                          #
# ------------------------------------------------------------------ #
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--model", type=str, default="classical",
                     choices=["classical", "qubit", "cv"],
                     help="Model type: classical | qubit | cv")
_parser.add_argument("--seed", type=int, default=0,
                     help="Random seed for reproducibility")
_args, _ = _parser.parse_known_args()
model_type = _args.model
seed = _args.seed

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)

# ------------------------------------------------------------------ #
#  Shared hyper-parameters and paths (reads equation flags from argv) #
# ------------------------------------------------------------------ #
from get_parameters import *
import get_parameters as params

# Select model class and paths based on --model
if model_type == "classical":
    from models import Net1d as ModelClass
    path_model    = params.model_classical
    path_loss_dir = params.loss_classical

elif model_type == "qubit":
    from models import QNet1d as ModelClass
    path_model    = params.model_qubits
    path_loss_dir = params.loss_qubits

else:  # cv
    from models import CVNet1d as ModelClass
    path_model    = params.model_cv
    path_loss_dir = params.loss_cv

plot_dir      = params.image_dir
seed_tag      = f"seed_{seed}"
path_loss_dir = os.path.join(path_loss_dir, seed_tag)
path_model    = path_model + f"_seed{seed}"

# ------------------------------------------------------------------ #
#  Device                                                             #
# ------------------------------------------------------------------ #
use_cuda = torch.cuda.is_available()
device   = torch.device("cuda:0" if use_cuda else "cpu")
print(f"Model:  {model_type}")
print(f"Seed:   {seed}")
print(f"Device: {device}")
if use_cuda:
    print(f"GPU:    {torch.cuda.get_device_name(0)}")
else:
    print("CUDA not available: running on CPU.")

os.makedirs(path_loss_dir, exist_ok=True)
os.makedirs(os.path.dirname(path_model), exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

# ------------------------------------------------------------------ #
#  Data                                                               #
# ------------------------------------------------------------------ #
dataloader = MatReader(params.data_path)

x_data = dataloader.read_field('a')[:,::sub]
y_data = dataloader.read_field('u')[:,::sub]

x_train = x_data[:ntrain,:]
y_train = y_data[:ntrain,:]
x_test  = x_data[-ntest:,:]
y_test  = y_data[-ntest:,:]

grid = np.linspace(0, 2*np.pi, s).reshape(1, s, 1)
grid = torch.tensor(grid, dtype=torch.float)
x_train = torch.cat([x_train.reshape(ntrain, s, 1), grid.repeat(ntrain, 1, 1)], dim=2)
x_test  = torch.cat([x_test.reshape(ntest,  s, 1), grid.repeat(ntest,  1, 1)], dim=2)

train_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(x_train, y_train),
    batch_size=batch_size, shuffle=True,  pin_memory=use_cuda)
test_loader  = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(x_test, y_test),
    batch_size=batch_size, shuffle=False, pin_memory=use_cuda)

# ------------------------------------------------------------------ #
#  Model                                                              #
# ------------------------------------------------------------------ #
model = ModelClass(modes, width).to(device)
print(f"Parameters: {model.count_params()}")

# ------------------------------------------------------------------ #
#  Training                                                           #
# ------------------------------------------------------------------ #
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
myloss    = LpLoss(size_average=False)

train_l2_hist, test_hist = [], []

for ep in range(epochs):
    model.train()
    t1 = default_timer()

    train_mse = 0.0
    train_l2  = 0.0

    for x, y in train_loader:
        x = x.to(device, non_blocking=use_cuda)
        y = y.to(device, non_blocking=use_cuda)

        optimizer.zero_grad()
        out = model(x)

        mse = F.mse_loss(out, y, reduction='mean')
        bs  = y.size(0)
        l2  = myloss(out.view(bs, -1), y.view(bs, -1))
        l2.backward()
        optimizer.step()

        train_mse += mse.item()
        train_l2  += l2.item()

    scheduler.step()

    model.eval()
    test_l2 = 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device, non_blocking=use_cuda)
            y = y.to(device, non_blocking=use_cuda)
            out = model(x)
            bs = y.size(0)
            test_l2 += myloss(out.view(bs, -1), y.view(bs, -1)).item()

    train_mse /= len(train_loader)
    train_l2  /= ntrain
    test_l2   /= ntest

    elapsed = default_timer() - t1
    print(
        f"Epoch {ep+1:3d}/{epochs} │ Time: {elapsed:6.2f}s │ "
        f"Train MSE: {train_mse:8.4e} │ "
        f"Train L2:  {train_l2:8.4e} │ "
        f"Test L2:   {test_l2:8.4e}"
    )
    train_l2_hist.append(train_l2)
    test_hist.append(test_l2)

# ------------------------------------------------------------------ #
#  Save loss CSV and model                                            #
# ------------------------------------------------------------------ #
df = pd.DataFrame({'train_full': train_l2_hist, 'test_full': test_hist}, index=range(1, epochs + 1))
df.index.name = 'epoch_in_phase'
csv_path = os.path.join(path_loss_dir, 'loss.csv')
df.to_csv(csv_path)
print(f"Saved loss history → {csv_path}")

torch.save(model, path_model)
print(f"Saved model        → {path_model}")

# ------------------------------------------------------------------ #
#  Prediction on test set                                             #
# ------------------------------------------------------------------ #
pred  = torch.zeros(y_test.shape, device=device)
index = 0
test_loader_single = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(x_test, y_test),
    batch_size=1, shuffle=False)

with torch.no_grad():
    for x, y in test_loader_single:
        x = x.to(device, non_blocking=use_cuda)
        y = y.to(device, non_blocking=use_cuda)
        out = model(x)
        pred[index] = out
        test_l2 = myloss(out.view(1, -1), y.view(1, -1)).item()
        print(index, test_l2)
        index += 1

pred_mat_path = os.path.join(plot_dir, f"{params.problem}_test.mat")
scipy.io.savemat(pred_mat_path, mdict={'pred': pred.cpu().numpy()})

# ------------------------------------------------------------------ #
#  Plot first test sample                                             #
# ------------------------------------------------------------------ #
ic0  = x_test[2, :, 0].detach().cpu().squeeze().numpy()
gt0  = y_test[2].detach().cpu().squeeze().numpy()
pr0  = pred[2].detach().cpu().squeeze().numpy()
err0 = pr0 - gt0

def _l2(a):
    return float(np.sqrt(np.mean(a**2)))

err_l2 = _l2(err0)

plt.rcParams.update({
    "font.size":       16,
    "axes.titlesize":  20,
    "axes.labelsize":  18,
    "legend.fontsize": 16,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
})

if gt0.ndim == 1:
    xx = np.linspace(0, 2 * np.pi, gt0.size)
    fig, (ax_ic, ax_cmp, ax_er) = plt.subplots(1, 3, figsize=(18, 5), sharex=True)

    ax_ic.plot(xx, ic0, color="#3F6DAA", linewidth=2.2)
    ax_ic.set_title("Initial Condition $u_0(x)$", fontweight="bold")
    ax_ic.set_xlabel("$x$")
    ax_ic.set_ylabel("$u_0$")
    ax_ic.grid(True, alpha=0.3)

    ax_cmp.plot(xx, gt0, color="#2E2E2E", linewidth=2.4, label="Ground Truth")
    ax_cmp.plot(xx, pr0, color="#C57C2C", linewidth=2.0, linestyle="--", label="Prediction")
    ax_cmp.set_title("Ground Truth vs Prediction", fontweight="bold")
    ax_cmp.set_xlabel("$x$")
    ax_cmp.set_ylabel("$u(x,T)$")
    ax_cmp.legend()
    ax_cmp.grid(True, alpha=0.3)

    ax_er.plot(xx, err0, color="#B03030", linewidth=2.0)
    ax_er.axhline(0, color="black", linewidth=0.8, linestyle=":")
    ax_er.set_title(f"Pointwise Error\n$\\|e\\|_2={err_l2:.3e}$", fontweight="bold")
    ax_er.set_xlabel("$x$")
    ax_er.set_ylabel("$\\hat{u} - u$")
    ax_er.grid(True, alpha=0.3)
else:
    gt_l2 = _l2(gt0)
    pr_l2 = _l2(pr0)
    vmin = min(gt0.min(), pr0.min())
    vmax = max(gt0.max(), pr0.max())
    fig, (ax_gt, ax_pr, ax_er) = plt.subplots(1, 3, figsize=(15, 4))
    fig.colorbar(ax_gt.imshow(gt0,  aspect='auto', origin='lower', vmin=vmin, vmax=vmax),
                 ax=ax_gt, fraction=0.046, pad=0.04)
    fig.colorbar(ax_pr.imshow(pr0,  aspect='auto', origin='lower', vmin=vmin, vmax=vmax),
                 ax=ax_pr, fraction=0.046, pad=0.04)
    fig.colorbar(ax_er.imshow(err0, aspect='auto', origin='lower', cmap='coolwarm'),
                 ax=ax_er, fraction=0.046, pad=0.04)
    ax_gt.set_title(f"Ground truth\n||u||₂={gt_l2:.3e}")
    ax_pr.set_title(f"Prediction\n||û||₂={pr_l2:.3e}")
    ax_er.set_title(f"Error\n||e||₂={err_l2:.3e}")
    for ax in (ax_gt, ax_pr, ax_er):
        ax.set_xlabel("index"); ax.set_ylabel("index")

plt.tight_layout()
pred_plot_path = os.path.join(plot_dir, f"{params.problem}_test_first.png")
plt.savefig(pred_plot_path, dpi=150)
plt.close(fig)
print(f"Saved figure       → {pred_plot_path}")
