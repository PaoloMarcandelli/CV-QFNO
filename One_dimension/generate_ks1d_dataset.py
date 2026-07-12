#!/usr/bin/env python3
"""Generate a 1D Kuramoto-Sivashinsky dataset compatible with the current FNO scripts.

Equation:  u_t + u u_x + u_xx + nu * u_xxxx = 0   on [0, 2*pi) periodic.

The output uses fields:
- ``a``: initial condition u(x, 0), shape (n_samples, n_grid)
- ``u``: solution at final time u(x, T), shape (n_samples, n_grid)

Time integration uses the ETDRK4 (exponential time-differencing Runge-Kutta 4)
scheme, which treats the linear part exactly in Fourier space and handles the
nonlinear term u*u_x explicitly.

By default it saves a MATLAB ``.mat`` file, so you can reuse the existing
``MatReader`` + training scripts by only changing the dataset path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 1D Kuramoto-Sivashinsky dataset."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data_KS/ks1d_data_nu1.0_T1.0_R10.mat",
        help="Output path (.mat or .npz). Default: %(default)s",
    )
    parser.add_argument("--n-samples", type=int, default=1200, help="Number of samples.")
    parser.add_argument("--n-grid", type=int, default=2**13, help="Number of spatial points.")
    parser.add_argument(
        "--nu",
        type=float,
        default=1.0,
        help="Hyper-diffusion coefficient (multiplies u_xxxx). Default: %(default)s",
    )
    parser.add_argument("--t-final", type=float, default=1.0, help="Final time T.")
    parser.add_argument(
        "--dt",
        type=float,
        default=1e-3,
        help="Time step for ETDRK4 integrator. Default: %(default)s",
    )
    parser.add_argument(
        "--max-mode",
        type=int,
        default=64,
        help="Maximum Fourier mode for random initial conditions.",
    )
    parser.add_argument(
        "--decay-power",
        type=float,
        default=2.5,
        help="Spectral decay exponent for random initial conditions.",
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.5,
        help="Target per-sample standard deviation of initial conditions.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def sample_initial_conditions(
    n_samples: int,
    n_grid: int,
    max_mode: int,
    decay_power: float,
    amplitude: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Random smooth periodic initial conditions on [0, 2*pi)."""
    if n_samples <= 0:
        raise ValueError("n_samples must be > 0.")
    if n_grid < 8:
        raise ValueError("n_grid must be >= 8.")
    if max_mode < 1 or max_mode >= n_grid // 2:
        raise ValueError("max_mode must be in [1, n_grid//2 - 1].")
    if amplitude <= 0:
        raise ValueError("amplitude must be > 0.")

    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False, dtype=np.float64)

    modes = np.arange(1, max_mode + 1, dtype=np.float64)
    scale = 1.0 / np.power(1.0 + modes**2, decay_power / 2.0)

    coeff_cos = rng.standard_normal((n_samples, max_mode)) * scale[None, :]
    coeff_sin = rng.standard_normal((n_samples, max_mode)) * scale[None, :]

    cos_basis = np.cos(modes[:, None] * x[None, :])  # (max_mode, n_grid)
    sin_basis = np.sin(modes[:, None] * x[None, :])  # (max_mode, n_grid)

    a = coeff_cos @ cos_basis + coeff_sin @ sin_basis

    # Normalize each sample to a controlled amplitude.
    sample_std = np.std(a, axis=1, keepdims=True)
    a = amplitude * a / (sample_std + 1e-12)
    return x, a


# ---------------------------------------------------------------------------
# ETDRK4 coefficients (Kassam & Trefethen, SIAM J. Sci. Comput. 2005)
# ---------------------------------------------------------------------------

def _etdrk4_coefficients(L: np.ndarray, dt: float, M: int = 32):
    """Compute ETDRK4 scalar coefficients for diagonal linear operator L.

    Uses Cauchy contour-integral trick with M points on a circle to avoid
    numerical cancellation near L=0.
    """
    E = np.exp(dt * L)
    E2 = np.exp(dt * L / 2.0)

    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)  # roots of unity

    # L[:, None] + r[None, :] -> (N, M) for contour evaluation
    LR = dt * L[:, None] + r[None, :]  # (N, M)

    Q  = dt * np.real(np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / LR**3, axis=1))
    f2 = dt * np.real(np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / LR**3, axis=1))
    f3 = dt * np.real(np.mean((-4.0 - 3.0 * LR - LR**2 + np.exp(LR) * (4.0 - LR)) / LR**3, axis=1))

    return E, E2, Q, f1, f2, f3


def solve_ks_etdrk4(
    initial: np.ndarray,
    nu: float,
    t_final: float,
    dt: float,
) -> np.ndarray:
    """Solve u_t + u u_x + u_xx + nu u_xxxx = 0 on [0,2*pi) with ETDRK4.

    Parameters
    ----------
    initial : (n_samples, n_grid)
    nu      : hyper-diffusion coefficient
    t_final : final time
    dt      : time step

    Returns
    -------
    u_final : (n_samples, n_grid)  solution at t = t_final
    """
    if nu <= 0:
        raise ValueError("nu must be > 0.")
    if t_final < 0:
        raise ValueError("t_final must be >= 0.")
    if dt <= 0:
        raise ValueError("dt must be > 0.")

    n_samples, n_grid = initial.shape
    n_steps = int(round(t_final / dt))

    # Wavenumbers for domain [0, 2*pi)
    k = np.fft.rfftfreq(n_grid, d=1.0 / n_grid)  # integer wavenumbers 0,1,...,N/2

    # Linear operator: L = -k^2 - nu*k^4  (from u_xx + nu*u_xxxx moved to RHS)
    L = -k**2 - nu * k**4

    # Precompute ETDRK4 coefficients (only depends on L and dt)
    E, E2, Q, f1, f2, f3 = _etdrk4_coefficients(L, dt)

    # Nonlinear term: N(u) = -0.5 * d(u^2)/dx  computed in Fourier space
    ik = 1j * k  # derivative operator

    # Transform initial conditions
    v = np.fft.rfft(initial, axis=1)  # (n_samples, n_grid//2+1)

    for _ in range(n_steps):
        # Nonlinear evaluations
        Nv = -0.5 * ik[None, :] * np.fft.rfft(np.fft.irfft(v, n=n_grid, axis=1) ** 2, axis=1)

        a = E2[None, :] * v + Q[None, :] * Nv
        Na = -0.5 * ik[None, :] * np.fft.rfft(np.fft.irfft(a, n=n_grid, axis=1) ** 2, axis=1)

        b = E2[None, :] * v + Q[None, :] * Na
        Nb = -0.5 * ik[None, :] * np.fft.rfft(np.fft.irfft(b, n=n_grid, axis=1) ** 2, axis=1)

        c = E2[None, :] * a + Q[None, :] * (2.0 * Nb - Nv)
        Nc = -0.5 * ik[None, :] * np.fft.rfft(np.fft.irfft(c, n=n_grid, axis=1) ** 2, axis=1)

        v = E[None, :] * v + Nv * f1[None, :] + 2.0 * (Na + Nb) * f2[None, :] + Nc * f3[None, :]

    u_final = np.fft.irfft(v, n=n_grid, axis=1)
    return u_final.real


def save_dataset(
    output_path: str | Path,
    x: np.ndarray,
    a: np.ndarray,
    u: np.ndarray,
    nu: float,
    t_final: float,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "x": x.astype(np.float32),
        "a": a.astype(np.float32),
        "u": u.astype(np.float32),
        "nu": np.array([[nu]], dtype=np.float32),
        "t_final": np.array([[t_final]], dtype=np.float32),
    }

    suffix = path.suffix.lower()
    if suffix == ".mat":
        try:
            import scipy.io  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Saving .mat requires scipy. Install scipy or save to .npz instead."
            ) from exc
        scipy.io.savemat(path.as_posix(), data)
    elif suffix == ".npz":
        np.savez(path.as_posix(), **data)
    else:
        raise ValueError("Unsupported extension. Use .mat or .npz.")

    return path


def main() -> None:
    args = parse_args()
    print(f"Generating KS dataset: nu={args.nu}, T={args.t_final}, dt={args.dt}, "
          f"N={args.n_grid}, samples={args.n_samples}")

    x, a = sample_initial_conditions(
        n_samples=args.n_samples,
        n_grid=args.n_grid,
        max_mode=args.max_mode,
        decay_power=args.decay_power,
        amplitude=args.amplitude,
        seed=args.seed,
    )

    u = solve_ks_etdrk4(a, nu=args.nu, t_final=args.t_final, dt=args.dt)
    out = save_dataset(args.output, x=x, a=a, u=u, nu=args.nu, t_final=args.t_final)

    print(f"Saved dataset to: {out}")
    print(f"a shape: {a.shape}, u shape: {u.shape}, x shape: {x.shape}")
    print(f"nu={args.nu}, T={args.t_final}")


if __name__ == "__main__":
    main()
