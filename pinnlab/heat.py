"""1D transient heat conduction in a rod (PDE) and its classical solvers.

Dimensionless form on x in [0, 1], t in [0, T]:   u_t = alpha * u_xx
Dirichlet boundaries u(0, t) = u(1, t) = 0 (both ends held at the reference temperature) and initial profile

    u(x, 0) = sin(pi x) + 0.5 sin(3 pi x).

The exact solution is a sum of two decaying Fourier modes, so the error of every method can be computed exactly.
For a physical rod of length L and diffusivity D, x = X / L and t = D * time / L^2 (alpha = 1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from .utils import mse, rel_l2

N_SNAPSHOTS = 101  # every solver stores the solution at t_j = j * T / 100


@dataclass(frozen=True)
class HeatParams:
    alpha: float = 1.0
    T: float = 0.2
    amp1: float = 1.0
    amp3: float = 0.5

    def initial(self, x: np.ndarray) -> np.ndarray:
        return self.amp1 * np.sin(np.pi * x) + self.amp3 * np.sin(3 * np.pi * x)

    def coefficient(self) -> float:
        """alpha * T, the diffusion coefficient after scaling time to [0, 1]."""
        return self.alpha * self.T


def exact(p: HeatParams, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Exact solution on the tensor grid. Returns array of shape (len(t), len(x))."""
    x = np.asarray(x)[None, :]
    t = np.asarray(t)[:, None]
    return (p.amp1 * np.exp(-p.alpha * np.pi ** 2 * t) * np.sin(np.pi * x)
            + p.amp3 * np.exp(-p.alpha * 9 * np.pi ** 2 * t) * np.sin(3 * np.pi * x))


def snapshot_times(p: HeatParams) -> np.ndarray:
    return np.linspace(0.0, p.T, N_SNAPSHOTS)


def ftcs(p: HeatParams, nx: int, r_target: float = 0.2) -> dict:
    """Explicit forward-time centred-space scheme. Stable for r = alpha dt / dx^2 <= 0.5; r = 0.2 on every grid
    keeps the refinement study clean (fixed r, so the error scales with dx^2)."""
    x = np.linspace(0.0, 1.0, nx)
    dx = x[1] - x[0]
    steps_per_snapshot = int(np.ceil(p.T / (r_target * dx ** 2 / p.alpha) / (N_SNAPSHOTS - 1)))
    n_steps = steps_per_snapshot * (N_SNAPSHOTS - 1)
    dt = p.T / n_steps
    r = p.alpha * dt / dx ** 2
    u = p.initial(x)
    u[0] = u[-1] = 0.0
    out = np.empty((N_SNAPSHOTS, nx))
    out[0] = u
    for j in range(1, N_SNAPSHOTS):
        for _ in range(steps_per_snapshot):
            u[1:-1] += r * (u[2:] - 2 * u[1:-1] + u[:-2])
        out[j] = u
    return {"x": x, "t": snapshot_times(p), "U": out, "n_steps": n_steps, "r": r}


def crank_nicolson(p: HeatParams, nx: int, dt_over_dx: float = 0.1) -> dict:
    """Implicit second-order Crank-Nicolson scheme (unconditionally stable), tridiagonal solve per step.
    The time step is dt = dt_over_dx * dx (never larger than T/100, the spacing of the stored snapshots)."""
    x = np.linspace(0.0, 1.0, nx)
    dx = x[1] - x[0]
    steps_per_snapshot = max(1, int(np.ceil(p.T / (dt_over_dx * dx) / (N_SNAPSHOTS - 1))))
    n_steps = steps_per_snapshot * (N_SNAPSHOTS - 1)
    dt = p.T / n_steps
    r = p.alpha * dt / dx ** 2
    m = nx - 2
    ab = np.zeros((3, m))
    ab[0, 1:] = -r / 2
    ab[1, :] = 1 + r
    ab[2, :-1] = -r / 2
    u = p.initial(x)
    u[0] = u[-1] = 0.0
    out = np.empty((N_SNAPSHOTS, nx))
    out[0] = u
    for j in range(1, N_SNAPSHOTS):
        for _ in range(steps_per_snapshot):
            inner = u[1:-1]
            rhs = inner + (r / 2) * (u[2:] - 2 * inner + u[:-2])
            u[1:-1] = solve_banded((1, 1), ab, rhs)
        out[j] = u
    return {"x": x, "t": snapshot_times(p), "U": out, "n_steps": n_steps, "r": r}


def heat_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    return {"mse": mse(pred, ref), "rel_l2": rel_l2(pred, ref)}
