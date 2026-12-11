"""PINN and data-only regression network for the damped projectile.

The network maps scaled time t_hat = t / T in [0, 1] to the scaled state (x/L, y/L, vx/v0, vy/v0).
In these variables the ODE system becomes

    dx/dt = vx,   dy/dt = vy,   dvx/dt = -kappa |v| vx,   dvy/dt = -gamma - kappa |v| vy

with kappa = k v0 T and gamma = g T / v0, and initial state (0, 0, cos(theta), sin(theta)).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .nets import MLP, grad
from .projectile import ProjectileParams, projectile_metrics
from .train import fit
from .utils import pick_device, set_seed, sync


class ProjectileModel:
    """Wraps the network and converts between physical and scaled quantities."""

    def __init__(self, p: ProjectileParams, net: MLP, device: torch.device):
        self.p, self.net, self.device = p, net, device

    @torch.no_grad()
    def predict(self, t_phys: np.ndarray) -> np.ndarray:
        """Physical states (n, 4) at the given times in seconds."""
        t_hat = torch.tensor(np.asarray(t_phys) / self.p.T, dtype=torch.float32, device=self.device).reshape(-1, 1)
        return self.p.from_scaled(self.net(t_hat).cpu().numpy().astype(float))

    def inference_time(self, t_phys: np.ndarray, repeat: int = 20) -> float:
        t_hat = torch.tensor(np.asarray(t_phys) / self.p.T, dtype=torch.float32, device=self.device).reshape(-1, 1)
        samples = []
        with torch.no_grad():
            for i in range(repeat + 2):
                sync(self.device)
                t0 = time.perf_counter()
                self.net(t_hat)
                sync(self.device)
                if i >= 2:
                    samples.append(time.perf_counter() - t0)
        return float(np.median(samples))


def _residuals(net: MLP, t: torch.Tensor, kappa: float, gamma: float) -> torch.Tensor:
    s = net(t)
    ds = torch.cat([grad(s[:, i], t) for i in range(4)], dim=1)
    x, y, vx, vy = s.unbind(dim=1)
    speed = torch.sqrt(vx ** 2 + vy ** 2 + 1e-12)
    return torch.stack([ds[:, 0] - vx,
                        ds[:, 1] - vy,
                        ds[:, 2] + kappa * speed * vx,
                        ds[:, 3] + gamma + kappa * speed * vy], dim=1)


def train_projectile(p: ProjectileParams, *, hidden_layers: int = 4, width: int = 32, activation: str = "tanh",
                     n_colloc: int = 200, adam_epochs: int = 3000, lbfgs_iters: int = 0, lr: float = 1e-3,
                     use_physics: bool = True, use_initial_condition: bool = True,
                     w_phys: float = 1.0, w_ic: float = 10.0, w_data: float = 1.0,
                     data: dict | None = None, seed: int = 0, device: str | None = None,
                     eval_t: np.ndarray | None = None, eval_ref: np.ndarray | None = None,
                     log_every: int = 100) -> tuple[ProjectileModel, dict]:
    """Train a network on the projectile problem.

    use_physics=True,  data=None  -> classic PINN (equations + initial condition, no measurements)
    use_physics=True,  data=...   -> PINN with noisy sensor data (data = {"t": seconds, "pos": (n, 2) metres})
    use_physics=False, data=...   -> standard data-driven regression with the same network (no physics, no IC)
    """
    set_seed(seed)
    dev = pick_device(device)
    net = MLP(1, 4, hidden_layers, width, activation).to(dev)
    model = ProjectileModel(p, net, dev)

    t_col = torch.linspace(0.0, 1.0, n_colloc, device=dev).reshape(-1, 1).requires_grad_(True)
    s0 = torch.tensor(p.to_scaled(p.initial_state()), dtype=torch.float32, device=dev)
    t0 = torch.zeros(1, 1, device=dev)
    if data is not None:
        t_obs = torch.tensor(np.asarray(data["t"]) / p.T, dtype=torch.float32, device=dev).reshape(-1, 1)
        pos_obs = torch.tensor(np.asarray(data["pos"]) / p.length_scale, dtype=torch.float32, device=dev)

    def loss_fn(m):
        total = torch.zeros((), device=dev)
        parts = {}
        if use_physics:
            r = _residuals(m, t_col, p.kappa, p.gamma)
            parts["physics"] = (r ** 2).mean()
            total = total + w_phys * parts["physics"]
        if use_physics and use_initial_condition:
            parts["initial"] = ((m(t0)[0] - s0) ** 2).mean()
            total = total + w_ic * parts["initial"]
        if data is not None:
            parts["data"] = ((m(t_obs)[:, :2] - pos_obs) ** 2).mean()
            total = total + w_data * parts["data"]
        return total, parts

    eval_fn = None
    if eval_t is not None and eval_ref is not None:
        def eval_fn(_m):
            return projectile_metrics(p, model.predict(eval_t), eval_ref)["rel_l2_pos"]

    result = fit(net, loss_fn, adam_epochs=adam_epochs, lr=lr, lbfgs_iters=lbfgs_iters,
                 log_every=log_every, eval_fn=eval_fn)
    return model, result
