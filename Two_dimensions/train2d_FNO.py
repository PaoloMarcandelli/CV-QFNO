import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt
from utilities3 import *

import operator
from functools import reduce
from functools import partial
import os
import glob
import argparse

from timeit import default_timer
import scipy.io
import pandas as pd
from get_params import get_params
from models import Net2d, QNet2d, CVNet2d

################################################################
# argomenti da terminale
################################################################

parser = argparse.ArgumentParser(description='Train FNO variants on 2D problems')
parser.add_argument('model_type', choices=['classical', 'qubit', 'cv'],
                    help='Modello da addestrare: classical, qubit, cv')
parser.add_argument('--task', choices=['navierstokes', 'darcyflow'], default='navierstokes',
                    help='Task: navierstokes (default) oppure darcyflow')
parser.add_argument('--seed', type=int, default=0,
                    help='Random seed per riproducibilità (default: 0)')
args, _ = parser.parse_known_args()

MODEL_TYPE = args.model_type
TASK       = args.task
SEED       = args.seed

torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
np.random.seed(SEED)

MODEL_NAMES = {
    'classical': 'classic_FNO',
    'qubit':     'qubit_FNO',
    'cv':        'cv_FNO',
}
MODEL_NAME = MODEL_NAMES[MODEL_TYPE]

################################################################
# parametri
################################################################

params = get_params()
ntrain      = params.ntrain
ntest       = params.ntest
modes       = params.modes
width       = params.width
batch_size  = params.bsize
epochs      = params.epochs
learning_rate   = params.learning_rate
scheduler_step  = params.scheduler_step
scheduler_gamma = params.scheduler_gamma

sub         = params.sub
S           = params.S
T_in        = params.T_in
T           = params.T
step        = params.step
nu          = params.nu
rf          = params.rf
orders_v    = params.orders_v
n_samples   = params.n_samples
offset      = params.offset

print(f"Task:    {TASK}")
print(f"Modello: {MODEL_NAME}")
print(f"Seed:    {SEED}")
print(f"Epoche: {epochs}, lr: {learning_rate}, step: {scheduler_step}, gamma: {scheduler_gamma}")

################################################################
# path  (tutto dentro navierstokes/ oppure darcyflow/)
################################################################

BASE_DIR = TASK   # 'navierstokes' oppure 'darcyflow'

if TASK == 'navierstokes':
    run_tag = f'{MODEL_NAME}{ntrain}_Adam_ep{epochs}_m{modes}_w{width}_T{T}'
else:
    run_tag = f'{MODEL_NAME}{ntrain}_Adam_ep{epochs}_m{modes}_w{width}_darcy'

path_model = os.path.join(BASE_DIR, 'model', MODEL_NAME, run_tag + f'_seed{SEED}')
path_loss  = os.path.join(BASE_DIR, 'Loss',  MODEL_NAME, f'seed_{SEED}')

os.makedirs(os.path.dirname(path_model), exist_ok=True)
os.makedirs(path_loss, exist_ok=True)

################################################################
# caricamento dati
################################################################

t1 = default_timer()

if TASK == 'navierstokes':
    # ---- Navier-Stokes: sequenza temporale ----
    TRAIN_PATH = f'ns_data_{nu}.mat'
    TEST_PATH  = f'ns_data_{nu}.mat'

    reader = MatReader(TRAIN_PATH)
    train_a = reader.read_field('u')[:ntrain,  ::sub, ::sub, offset:offset+T_in]
    train_u = reader.read_field('u')[:ntrain,  ::sub, ::sub, offset+T_in:offset+T+T_in]

    reader = MatReader(TEST_PATH)
    test_a  = reader.read_field('u')[-ntest:,  ::sub, ::sub, offset:offset+T_in]
    test_u  = reader.read_field('u')[-ntest:,  ::sub, ::sub, offset+T_in:offset+T+T_in]

    print(train_u.shape)
    print(test_u.shape)
    assert S == train_u.shape[-2]
    assert T == train_u.shape[-1]

    train_a = train_a.reshape(ntrain, S, S, T_in)
    test_a  = test_a.reshape(ntest,  S, S, T_in)

    gridx = torch.tensor(np.linspace(0, 1, S), dtype=torch.float)
    gridx = gridx.reshape(1, S, 1, 1).repeat([1, 1, S, 1])
    gridy = torch.tensor(np.linspace(0, 1, S), dtype=torch.float)
    gridy = gridy.reshape(1, 1, S, 1).repeat([1, S, 1, 1])

    train_a = torch.cat((gridx.repeat([ntrain, 1, 1, 1]), gridy.repeat([ntrain, 1, 1, 1]), train_a), dim=-1)
    test_a  = torch.cat((gridx.repeat([ntest,  1, 1, 1]), gridy.repeat([ntest,  1, 1, 1]), test_a),  dim=-1)

else:
    # ---- Darcy Flow: problema statico a -> u ----
    # Cerca il file darcy_2d*.mat più recente nella directory corrente
    darcy_files = sorted(glob.glob('darcy_2d*.mat'), key=os.path.getmtime, reverse=True)
    if not darcy_files:
        raise FileNotFoundError("Nessun file darcy_2d*.mat trovato. Genera il dataset con darcy_2d.py.")
    DATA_PATH = darcy_files[0]
    print(f"Dataset Darcy: {DATA_PATH}")

    reader = MatReader(DATA_PATH)
    a_full = reader.read_field('coeff')   # (N, s_full, s_full)
    u_full = reader.read_field('sol')     # (N, s_full, s_full)

    train_a_raw = a_full[:ntrain,  ::sub, ::sub]   # (ntrain, S, S)
    train_u_raw = u_full[:ntrain,  ::sub, ::sub]
    test_a_raw  = a_full[-ntest:,  ::sub, ::sub]
    test_u_raw  = u_full[-ntest:,  ::sub, ::sub]

    S_actual = train_a_raw.shape[-1]
    print(f"Risoluzione effettiva dopo sub={sub}: {S_actual}x{S_actual}")

    gridx = torch.tensor(np.linspace(0, 1, S_actual), dtype=torch.float)
    gridx = gridx.reshape(1, S_actual, 1, 1).repeat([1, 1, S_actual, 1])
    gridy = torch.tensor(np.linspace(0, 1, S_actual), dtype=torch.float)
    gridy = gridy.reshape(1, 1, S_actual, 1).repeat([1, S_actual, 1, 1])

    # (batch, S, S, 3): x_grid, y_grid, a(x)
    train_a = torch.cat([gridx.repeat([ntrain, 1, 1, 1]),
                         gridy.repeat([ntrain, 1, 1, 1]),
                         train_a_raw.unsqueeze(-1)], dim=-1)
    test_a  = torch.cat([gridx.repeat([ntest,  1, 1, 1]),
                         gridy.repeat([ntest,  1, 1, 1]),
                         test_a_raw.unsqueeze(-1)],  dim=-1)

    # (batch, S, S, 1)
    train_u = train_u_raw.unsqueeze(-1)
    test_u  = test_u_raw.unsqueeze(-1)

    S = S_actual   # aggiorna S con il valore reale
    T = 1

train_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(train_a, train_u), batch_size=batch_size, shuffle=True)
test_loader  = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(test_a,  test_u),  batch_size=batch_size, shuffle=False)

t2 = default_timer()
print(f'Preprocessing terminato in {t2-t1:.2f}s')
device = torch.device('cuda')

################################################################
# modello
################################################################

in_ch = 3 if TASK == 'darcyflow' else T_in + 2   # Darcy: (x,y,a)  |  NS: (x,y,T_in steps)

if MODEL_TYPE == 'classical':
    model = Net2d(modes, width, in_channels=in_ch).cuda()
elif MODEL_TYPE == 'qubit':
    model = QNet2d(modes, width, in_channels=in_ch).cuda()
elif MODEL_TYPE == 'cv':
    model = CVNet2d(modes, width, in_channels=in_ch).cuda()

print(f'Parametri: {model.count_params()}')

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step, gamma=scheduler_gamma)

myloss = LpLoss(size_average=False)
gridx = gridx.to(device)
gridy = gridy.to(device)

################################################################
# training
################################################################

train_full_history = []
test_full_history  = []

for ep in range(epochs):
    model.train()
    t_start = default_timer()
    train_l2_step = 0.0
    train_l2_full = 0.0

    for xx, yy in train_loader:
        xx = xx.to(device)
        yy = yy.to(device)

        if TASK == 'navierstokes':
            # ---- autoregressive loop ----
            loss = 0.0
            for t in range(0, T, step):
                y  = yy[..., t:t+step]
                im = model(xx)
                loss += myloss(im.reshape(im.shape[0], -1), y.reshape(y.shape[0], -1))

                if t == 0:
                    pred = im
                else:
                    pred = torch.cat((pred, im), dim=-1)

                xx = torch.cat([
                    gridx.repeat(batch_size, 1, 1, 1),
                    gridy.repeat(batch_size, 1, 1, 1),
                    xx[..., 2+step:], im
                ], dim=-1)

            train_l2_step += loss.item()
            l2_full = myloss(pred.reshape(pred.shape[0], -1), yy.reshape(yy.shape[0], -1))
            train_l2_full += l2_full.item()

        else:
            # ---- Darcy: forward diretto a -> u ----
            pred = model(xx)                        # (batch, S, S, 1)
            loss = myloss(pred.reshape(pred.shape[0], -1), yy.reshape(yy.shape[0], -1))
            train_l2_step += loss.item()
            train_l2_full += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # ---- valutazione ----
    test_l2_step = 0.0
    test_l2_full = 0.0
    with torch.no_grad():
        for xx, yy in test_loader:
            xx = xx.to(device)
            yy = yy.to(device)

            if TASK == 'navierstokes':
                loss = 0.0
                for t in range(0, T, step):
                    y  = yy[..., t:t+step]
                    im = model(xx)
                    loss += myloss(im.reshape(batch_size, -1), y.reshape(batch_size, -1))

                    if t == 0:
                        pred = im
                    else:
                        pred = torch.cat((pred, im), dim=-1)

                    xx = torch.cat([
                        gridx.repeat(batch_size, 1, 1, 1),
                        gridy.repeat(batch_size, 1, 1, 1),
                        xx[..., 2+step:], im
                    ], dim=-1)

                test_l2_step += loss.item()
                test_l2_full += myloss(pred.reshape(batch_size, -1), yy.reshape(batch_size, -1)).item()

            else:
                pred = model(xx)
                l2  = myloss(pred.reshape(pred.shape[0], -1), yy.reshape(yy.shape[0], -1))
                test_l2_step += l2.item()
                test_l2_full += l2.item()

    elapsed = default_timer() - t_start
    scheduler.step()

    if TASK == 'navierstokes':
        denom_step = ntrain * (T / step)
    else:
        denom_step = ntrain

    print(f"Epoch {ep+1:3d}/{epochs} │ "
          f"Time: {elapsed:6.2f}s │ "
          f"Train step L2: {train_l2_step/denom_step:8.4e} │ "
          f"Train full L2: {train_l2_full/ntrain:8.4e} │ "
          f"Test  step L2: {test_l2_step/(ntest if TASK=='darcyflow' else ntest*(T/step)):8.4e} │ "
          f"Test  full L2: {test_l2_full/ntest:8.4e}")

    train_full_history.append(train_l2_full / ntrain)
    test_full_history.append(test_l2_full / ntest)

################################################################
# salvataggio
################################################################

df = pd.DataFrame(
    {'train_full': train_full_history, 'test_full': test_full_history},
    index=range(1, epochs + 1)
)
df.index.name = 'epoch_in_phase'
csv_path = os.path.join(path_loss, 'loss.csv')
df.to_csv(csv_path)
print(f"→ Loss salvata in {csv_path}")

torch.save(model, path_model)
print(f"→ Modello salvato in {path_model}")
