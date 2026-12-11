"""PINN and data-only regression network for 1D transient heat conduction.

Inputs are (x, t_hat) with t_hat = t / T in [0, 1]; the network returns u. With c = alpha T the PDE becomes

    u_t_hat = c * u_xx   on (0, 1) x (0, 1)

and the loss is  L = w_phys * L_physics + w_ic * L_initial + w_bc * L_boundary (+ w_data * L_data).
"""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy.stats import qmc

from .heat import HeatParams, heat_metrics, exact
from .nets import MLP, grad
from .train import fit
from .utils import pick_device, set_seed, sync


class HeatModel:
    def __init__(self, p: HeatParams, net: MLP, device: torch.device):
        self.p, self.net, self.device = p, net, device

    def _inputs(self, x: np.ndarray, t: np.ndarray) -> torch.Tensor:
        xx, tt = np.meshgrid(x, np.asarray(t) / self.p.T)
        grid = np.stack([xx.ravel(), tt.ravel()], axis=1)
        return torch.tensor(grid, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def predict_grid(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Temperature on the tensor grid, shape (len(t), len(x))."""
        out = self.net(self._inputs(x, t)).cpu().numpy().astype(float)
        return out.reshape(len(t), len(x))

    def inference_time(self, x: np.ndarray, t: np.ndarray, repeat: int = 20) -> float:
        inputs = self._inputs(x, t)
        samples = []
        with torch.no_grad():
            for i in range(repeat + 2):
                sync(self.device)
                t0 = time.perf_counter()
                self.net(inputs)
                sync(self.device)
                if i >= 2:
                    samples.append(time.perf_counter() - t0)
        return float(np.median(samples))


def train_heat(p: HeatParams, *, hidden_layers: int = 4, width: int = 50, activation: str = "tanh",
               n_colloc: int = 2000, n_ic: int = 100, n_bc: int = 100,
               adam_epochs: int = 3000, lbfgs_iters: int = 0, lr: float = 1e-3,
               use_physics: bool = True, use_initial_boundary: bool = True,
               w_phys: float = 1.0, w_ic: float = 10.0, w_bc: float = 10.0, w_data: float = 1.0,
               data: dict | None = None, seed: int = 0, device: str | None = None,
               eval_x: np.ndarray | None = None, eval_t: np.ndarray | None = None,
               log_every: int = 100) -> tuple[HeatModel, dict]:
    """Train a network on the heat problem.

    use_physics=True,  data=None -> classic PINN (PDE + initial + boundary conditions, no measurements)
    use_physics=True,  data=...  -> PINN with noisy sensors (data = {"x": .., "t": .., "u": ..})
    use_physics=False, data=...  -> standard data-driven regression with the same network
    """
    set_seed(seed)
    dev = pick_device(device)
    net = MLP(2, 1, hidden_layers, width, activation).to(dev)
    model = HeatModel(p, net, dev)
    c = p.coefficient()
    rng_seed = 1000 + seed

    colloc = qmc.LatinHypercube(d=2, seed=rng_seed).random(n_colloc)
    xt = torch.tensor(colloc, dtype=torch.float32, device=dev).requires_grad_(True)
    x_ic = torch.tensor(np.stack([np.linspace(0, 1, n_ic), np.zeros(n_ic)], axis=1), dtype=torch.float32, device=dev)
    u_ic = torch.tensor(p.initial(np.linspace(0, 1, n_ic)), dtype=torch.float32, device=dev).reshape(-1, 1)
    t_bc = np.linspace(0, 1, n_bc)
    bc = torch.tensor(np.concatenate([np.stack([np.zeros(n_bc), t_bc], axis=1),
                                      np.stack([np.ones(n_bc), t_bc], axis=1)]), dtype=torch.float32, device=dev)
    if data is not None:
        obs_in = torch.tensor(np.stack([np.asarray(data["x"]), np.asarray(data["t"]) / p.T], axis=1),
                              dtype=torch.float32, device=dev)
        obs_u = torch.tensor(np.asarray(data["u"]), dtype=torch.float32, device=dev).reshape(-1, 1)

    def loss_fn(m):
        total = torch.zeros((), device=dev)
        parts = {}
        if use_physics:
            u = m(xt)
            g1 = grad(u, xt)
            u_x, u_t = g1[:, 0:1], g1[:, 1:2]
            u_xx = grad(u_x, xt)[:, 0:1]
            parts["physics"] = ((u_t - c * u_xx) ** 2).mean()
            total = total + w_phys * parts["physics"]
        if use_initial_boundary:
            parts["initial"] = ((m(x_ic) - u_ic) ** 2).mean()
            parts["boundary"] = (m(bc) ** 2).mean()
            total = total + w_ic * parts["initial"] + w_bc * parts["boundary"]
        if data is not None:
            parts["data"] = ((m(obs_in) - obs_u) ** 2).mean()
            total = total + w_data * parts["data"]
        return total, parts

    eval_fn = None
    if eval_x is not None and eval_t is not None:
        ref_small = exact(p, eval_x, eval_t)

        def eval_fn(_m):
            return heat_metrics(model.predict_grid(eval_x, eval_t), ref_small)["rel_l2"]

    result = fit(net, loss_fn, adam_epochs=adam_epochs, lr=lr, lbfgs_iters=lbfgs_iters,
                 log_every=log_every, eval_fn=eval_fn)
    return model, result
