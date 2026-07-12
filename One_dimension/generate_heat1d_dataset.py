#!/usr/bin/env python3
"""Generate a 1D heat equation dataset compatible with the current FNO scripts.

Equation:   u_t = nu * u_xx,   x in [0, 2*pi), periodic BC.

Exact spectral solution:
    u_hat_k(T) = u_hat_k(0) * exp(-nu * k^2 * T)

With nu=0.1 and T=1, modes k>=10 decay to <1% of their initial amplitude,
making the operator a strong low-pass filter. This is the benchmark used in
the paper (Table 4b): FNO overfits due to its unconstrained complex weights,
while QFNO/CV-QFNO generalise better with orthogonal parameterisation.

Optionally set --velocity != 0 to generate advection-diffusion data instead:
    u_t = nu * u_xx - v * u_x

The output uses fields:
- ``a``: initial condition u(x, 0), shape (n_samples, n_grid)
- ``u``: solution at final time u(x, T), shape (n_samples, n_grid)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate 1D heat equation dataset.")
    parser.add_argument(
        "--output",
        type=str,
        default="data_Heat/heat1d_data_nu0.1_T1.0_R10.mat",
        help="Output path (.mat or .npz). Default: %(default)s",
    )
    parser.add_argument("--n-samples", type=int, default=1200, help="Number of samples.")
    parser.add_argument("--n-grid", type=int, default=2**13, help="Number of spatial points.")
    parser.add_argument("--nu", type=float, default=0.1,
                        help="Diffusion coefficient (paper uses 0.1).")
    parser.add_argument("--velocity", type=float, default=0.0,
                        help="Advection speed (default 0 = pure heat equation; set != 0 for advection-diffusion).")
    parser.add_argument("--t-final", type=float, default=1.0, help="Final time T.")
    parser.add_argument("--gamma", type=float, default=2.5,
                        help="Spectral decay exponent del GRF: C = sigma^2*(-Δ+tau^2)^(-gamma).")
    parser.add_argument("--tau", type=float, default=7.0,
                        help="Parametro di regolarizzazione del GRF.")
    parser.add_argument("--sigma", type=float, default=49.0,
                        help="Ampiezza del GRF.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def sample_initial_conditions(
    n_samples: int,
    n_grid: int,
    gamma: float,
    tau: float,
    sigma: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Campiona condizioni iniziali come GRF periodico su [0, 2π).
    Spettro: sigma * (k^2 + tau^2)^(-gamma/2)  per k = 0..n_grid//2.
    Stessa logica di generate_burger1d_dataset.py, adattata a [0, 2π).
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False, dtype=np.float64)

    k = np.arange(0, n_grid // 2 + 1, dtype=np.float64)
    eigs = sigma * (k**2 + tau**2) ** (-gamma / 2.0)

    c = np.zeros((n_samples, n_grid // 2 + 1), dtype=np.complex128)
    # k=0: media zero
    Kmax = n_grid // 2
    if Kmax >= 2:
        kk = np.arange(1, Kmax, dtype=int)
        std = eigs[kk]
        c[:, kk] = (rng.standard_normal((n_samples, len(kk)))
                    + 1j * rng.standard_normal((n_samples, len(kk)))) * std[None, :]
    if n_grid % 2 == 0:
        c[:, Kmax] = rng.standard_normal(n_samples) * eigs[Kmax]

    a = np.fft.irfft(c, n=n_grid, axis=1).real
    # Normalizzazione analoga a Burgers: max-abs per campione
    a /= np.max(np.abs(a), axis=1, keepdims=True) + 1e-12
    return x, a


def solve_advdiff_periodic(
    initial: np.ndarray, nu: float, velocity: float, t_final: float
) -> np.ndarray:
    """Exact spectral evolution for u_t = nu*u_xx - v*u_x on [0, 2*pi), periodic BC.

    The exact solution per Fourier mode k is:
        u_hat_k(T) = u_hat_k(0) * exp((-nu*k^2 - i*v*k) * T)

    The real part of the irfft gives the physical solution.
    Setting velocity=0 recovers the pure heat equation.
    """
    if nu <= 0:
        raise ValueError("nu must be > 0.")
    if t_final < 0:
        raise ValueError("t_final must be >= 0.")

    n_grid = initial.shape[1]
    # Integer wavenumbers k = 0, 1, ..., n_grid//2  (rfft convention on [0, 2pi))
    k = np.fft.rfftfreq(n_grid) * n_grid   # shape (n_grid//2 + 1,), values 0,1,...,n//2

    # Complex multiplier: exp((-nu*k^2 - i*v*k) * T)
    exponent = (-nu * k**2 - 1j * velocity * k) * t_final
    multiplier = np.exp(exponent)   # shape (n_grid//2 + 1,)

    u_hat = np.fft.rfft(initial, axis=1)            # (n_samples, n_grid//2 + 1)
    u_final = np.fft.irfft(u_hat * multiplier[None, :], n=n_grid, axis=1)
    return u_final.real


def save_dataset(
    output_path: str | Path,
    x: np.ndarray,
    a: np.ndarray,
    u: np.ndarray,
    nu: float,
    velocity: float,
    t_final: float,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "x": x.astype(np.float32),
        "a": a.astype(np.float32),
        "u": u.astype(np.float32),
        "nu": np.array([[nu]], dtype=np.float32),
        "velocity": np.array([[velocity]], dtype=np.float32),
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
    x, a = sample_initial_conditions(
        n_samples=args.n_samples,
        n_grid=args.n_grid,
        gamma=args.gamma,
        tau=args.tau,
        sigma=args.sigma,
        seed=args.seed,
    )
    u = solve_advdiff_periodic(a, nu=args.nu, velocity=args.velocity, t_final=args.t_final)
    out = save_dataset(
        args.output, x=x, a=a, u=u,
        nu=args.nu, velocity=args.velocity, t_final=args.t_final,
    )

    # Report fraction of energy surviving per characteristic mode
    k_char = int(np.sqrt(1.0 / (args.nu + 1e-12)))
    decay_char = float(np.exp(-args.nu * k_char**2 * args.t_final))

    print(f"Saved dataset to: {out}")
    print(f"a shape: {a.shape}, u shape: {u.shape}, x shape: {x.shape}")
    print(f"nu={args.nu}, velocity={args.velocity}, T={args.t_final}")
    print(f"Spectral decay at k=1:  exp(-nu*1*T)  = {np.exp(-args.nu * 1 * args.t_final):.4f}")
    print(f"Spectral decay at k=10: exp(-nu*100*T) = {np.exp(-args.nu * 100 * args.t_final):.4f}")
    print(f"Spectral decay at k=30: exp(-nu*900*T) = {np.exp(-args.nu * 900 * args.t_final):.4f}")
    print(f"Characteristic mode k~{k_char}: amplitude fraction = {decay_char:.4f}")


if __name__ == "__main__":
    main()
