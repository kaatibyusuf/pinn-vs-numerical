"""2D projectile motion with quadratic air drag (ODE system) and its classical solvers.

State s = (x, y, vx, vy). With drag coefficient k (1/m, equal to c_d * rho * A / (2 m)):

    dx/dt  = vx                          dvx/dt = -k |v| vx
    dy/dt  = vy                          dvy/dt = -g - k |v| vy
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .utils import mse, rel_l2


@dataclass(frozen=True)
class ProjectileParams:
    g: float = 9.81          # m/s^2
    k: float = 0.01          # 1/m, quadratic drag coefficient per unit mass
    v0: float = 30.0         # m/s, launch speed
    angle_deg: float = 45.0  # launch angle
    T: float = 2.5           # s, simulated duration (the ball stays above ground for all of it)

    @property
    def vx0(self) -> float:
        return self.v0 * np.cos(np.deg2rad(self.angle_deg))

    @property
    def vy0(self) -> float:
        return self.v0 * np.sin(np.deg2rad(self.angle_deg))

    @property
    def length_scale(self) -> float:
        return self.v0 * self.T

    @property
    def kappa(self) -> float:
        """Dimensionless drag number k * v0 * T."""
        return self.k * self.v0 * self.T

    @property
    def gamma(self) -> float:
        """Dimensionless gravity number g * T / v0."""
        return self.g * self.T / self.v0

    def initial_state(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.vx0, self.vy0])

    def scales(self) -> np.ndarray:
        return np.array([self.length_scale, self.length_scale, self.v0, self.v0])

    def to_scaled(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(states) / self.scales()

    def from_scaled(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(states) * self.scales()


def rhs(t: float, s: np.ndarray, p: ProjectileParams) -> np.ndarray:
    speed = np.hypot(s[2], s[3])
    return np.array([s[2], s[3], -p.k * speed * s[2], -p.g - p.k * speed * s[3]])


def reference_solution(p: ProjectileParams, t_eval: np.ndarray) -> np.ndarray:
    """High-precision reference (SciPy DOP853, rtol = atol = 1e-12). Returns array (len(t_eval), 4)."""
    sol = solve_ivp(rhs, (0.0, p.T), p.initial_state(), method="DOP853", t_eval=t_eval,
                    rtol=1e-12, atol=1e-12, args=(p,))
    return sol.y.T


def rk4(p: ProjectileParams, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Classical fixed-step fourth-order Runge-Kutta. Returns (t, states) with n_steps + 1 rows."""
    h = p.T / n_steps
    s = p.initial_state()
    out = np.empty((n_steps + 1, 4))
    out[0] = s
    for i in range(n_steps):
        k1 = rhs(0.0, s, p)
        k2 = rhs(0.0, s + 0.5 * h * k1, p)
        k3 = rhs(0.0, s + 0.5 * h * k2, p)
        k4 = rhs(0.0, s + h * k3, p)
        s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i + 1] = s
    return np.linspace(0.0, p.T, n_steps + 1), out


def scipy_rk45(p: ProjectileParams, t_eval: np.ndarray, rtol: float):
    """SciPy's adaptive Dormand-Prince RK45 evaluated at t_eval. Returns (states, number of RHS evaluations)."""
    sol = solve_ivp(rhs, (0.0, p.T), p.initial_state(), method="RK45", t_eval=t_eval,
                    rtol=rtol, atol=rtol * 1e-3, args=(p,))
    return sol.y.T, int(sol.nfev)


def projectile_metrics(p: ProjectileParams, pred: np.ndarray, ref: np.ndarray) -> dict:
    """Errors between two (n, 4) physical state arrays.

    mse_pos      mean squared position error in m^2
    rel_l2_pos   relative L2 error of the (x, y) trajectory
    rel_l2_all   relative L2 error of all four variables in dimensionless (scaled) units
    """
    return {
        "mse_pos": mse(pred[:, :2], ref[:, :2]),
        "rel_l2_pos": rel_l2(pred[:, :2], ref[:, :2]),
        "rel_l2_all": rel_l2(p.to_scaled(pred), p.to_scaled(ref)),
    }
