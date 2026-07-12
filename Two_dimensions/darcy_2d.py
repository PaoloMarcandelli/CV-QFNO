# File: darcy_2d.py
# Generates a 2D Darcy flow dataset:
#   -div(a(x) * grad(u(x))) = f,  x in [0,1]^2
#   u = 0 on boundary
#
# a(x): permeability field (GRF thresholded -> two-phase medium)
# u(x): pressure/head field (solution)
# f   : forcing term (constant = 1)

import argparse
import torch
import numpy as np
import scipy.io
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from random_fields import GaussianRF
from timeit import default_timer


def build_darcy_matrix(a_np: np.ndarray, s: int) -> sp.csr_matrix:
    """
    Vectorized assembly of the FD stiffness matrix for
        -div(a grad u) = f  with u=0 on boundary.

    Uses cell-face harmonic averages for the permeability.
    Grid: s x s nodes on [0,1]^2, uniform spacing h = 1/(s-1).

    Returns a sparse (s^2, s^2) CSR matrix.
    """
    h = 1.0 / (s - 1)
    eps = 1e-10  # avoid division by zero

    # ---------- face-centred harmonic averages ----------
    # a_{i+1/2, j}: between column i and i+1  (shape (s-1, s))
    ar = 2.0 * a_np[:-1, :] * a_np[1:, :] / (a_np[:-1, :] + a_np[1:, :] + eps)
    # a_{i, j+1/2}: between row j and j+1     (shape (s, s-1))
    at = 2.0 * a_np[:, :-1] * a_np[:, 1:] / (a_np[:, :-1] + a_np[:, 1:] + eps)

    # ---------- interior node indices ----------
    i_int = np.arange(1, s - 1)  # interior row indices
    j_int = np.arange(1, s - 1)  # interior col indices
    II, JJ = np.meshgrid(i_int, j_int, indexing='ij')  # (s-2, s-2)
    II = II.ravel()
    JJ = JJ.ravel()

    flat = lambda i, j: i * s + j   # 2-D -> 1-D index

    center_idx = flat(II, JJ)

    # permeability coefficients at the four faces of each interior node
    c_r = ar[II,     JJ    ] / h**2   # right  a_{i+1/2, j}
    c_l = ar[II - 1, JJ    ] / h**2   # left   a_{i-1/2, j}
    c_t = at[II,     JJ    ] / h**2   # top    a_{i, j+1/2}
    c_b = at[II,     JJ - 1] / h**2   # bottom a_{i, j-1/2}
    c_c = c_r + c_l + c_t + c_b       # diagonal

    # ---------- COO for interior nodes ----------
    row  = np.tile(center_idx, 5)
    col  = np.concatenate([flat(II + 1, JJ),   # right neighbour
                           flat(II - 1, JJ),   # left  neighbour
                           flat(II,     JJ + 1),  # top   neighbour
                           flat(II,     JJ - 1),  # bot   neighbour
                           center_idx])           # diagonal
    data = np.concatenate([-c_r, -c_l, -c_t, -c_b, c_c])

    # ---------- Dirichlet boundary: identity rows ----------
    # top/bottom rows and left/right columns
    b_i = np.concatenate([np.zeros(s, int), np.full(s, s-1, int),
                           np.arange(1, s-1), np.arange(1, s-1)])
    b_j = np.concatenate([np.arange(s), np.arange(s),
                           np.zeros(s-2, int), np.full(s-2, s-1, int)])
    b_idx = flat(b_i, b_j)
    row  = np.concatenate([row,  b_idx])
    col  = np.concatenate([col,  b_idx])
    data = np.concatenate([data, np.ones(len(b_idx))])

    N_dof = s * s
    return sp.csr_matrix((data, (row, col)), shape=(N_dof, N_dof))


def darcy_solve(a: torch.Tensor, f_val: float, s: int) -> np.ndarray:
    """
    Solve -div(a grad u) = f_val on [0,1]^2, u=0 on boundary.

    Parameters
    ----------
    a     : (s, s) permeability field (torch.Tensor, any device)
    f_val : scalar forcing (float)
    s     : grid resolution

    Returns
    -------
    u : (s, s) numpy array
    """
    a_np = a.cpu().numpy().astype(np.float64)

    A = build_darcy_matrix(a_np, s)

    # RHS: f on interior, 0 on boundary (already handled by identity rows)
    rhs = np.zeros(s * s)
    i_int = np.arange(1, s - 1)
    II, JJ = np.meshgrid(i_int, i_int, indexing='ij')
    interior_idx = II.ravel() * s + JJ.ravel()
    rhs[interior_idx] = f_val

    u_flat = spla.spsolve(A, rhs)
    return u_flat.reshape(s, s).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description='Generate 2D Darcy flow dataset')
    parser.add_argument('--N', type=int, default=500, help='Number of samples (default: 500)')
    parser.add_argument('--s', type=int, default=421, help='Grid resolution s×s (default: 421)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ------------------------------------------------------------------ #
    # Dataset parameters
    # ------------------------------------------------------------------ #
    s   = args.s
    N   = args.N
    f   = 1.0    # constant forcing term

    # GRF parameters for permeability field
    #   alpha=2, tau=3 → moderately smooth fields
    GRF = GaussianRF(2, s, alpha=2, tau=3, device=device)

    print(f"Dataset settings -> samples: {N}, grid size: {s}x{s}")

    a_data = np.zeros((N, s, s), dtype=np.float32)
    u_data = np.zeros((N, s, s), dtype=np.float32)

    t0 = default_timer()
    print("Starting dataset generation...")

    for i in range(N):
        # 1. Sample GRF and threshold to two-phase permeability
        #    a = 12  where GRF >= 0
        #    a =  3  where GRF <  0
        #    (same convention as Li et al. 2020 / FNO paper)
        sample = GRF.sample(1)[0]   # (s, s)
        a_phys = torch.where(sample >= 0,
                             torch.tensor(12.0, device=device),
                             torch.tensor( 3.0, device=device))

        # 2. Solve Darcy PDE
        u = darcy_solve(a_phys, f, s)

        a_data[i] = a_phys.cpu().numpy()
        u_data[i] = u

        if (i + 1) % 50 == 0 or i == 0:
            elapsed = default_timer() - t0
            avg = elapsed / (i + 1)
            remaining = avg * (N - i - 1)
            print(f"  [{i+1:4d}/{N}] elapsed: {elapsed:6.1f}s | "
                  f"avg/sample: {avg:.2f}s | ETA: {remaining:.0f}s")

    elapsed_total = default_timer() - t0
    print(f"Generation complete: {N} samples in {elapsed_total:.1f}s")

    # ------------------------------------------------------------------ #
    # Save dataset
    # ------------------------------------------------------------------ #
    out_file = f'darcy_2d_N{N}_s{s}.mat'
    print(f"Saving dataset to '{out_file}'...")
    scipy.io.savemat(out_file, mdict={
        'coeff': a_data,   # permeability field a(x)  [N, s, s]
        'sol':   u_data,   # pressure field u(x)      [N, s, s]
    })
    print("Dataset saved successfully.")
    print()
    print("Key tensors:")
    print(f"  coeff  (a): {a_data.shape}  dtype={a_data.dtype}")
    print(f"  sol    (u): {u_data.shape}  dtype={u_data.dtype}")


if __name__ == '__main__':
    main()