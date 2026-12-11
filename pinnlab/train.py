"""Generic training loop: Adam with exponential learning-rate decay, optionally finished with L-BFGS."""
from __future__ import annotations

import copy
import math
import time
from typing import Callable

import torch

LossFn = Callable[[torch.nn.Module], tuple[torch.Tensor, dict]]


def fit(model: torch.nn.Module, loss_fn: LossFn, *, adam_epochs: int, lr: float = 1e-3,
        lr_final_factor: float = 0.05, lbfgs_iters: int = 0, log_every: int = 100,
        eval_fn: Callable[[torch.nn.Module], float] | None = None) -> dict:
    """Train `model` by minimising loss_fn(model)[0].

    Returns a dict with the training history (epoch, loss, error), wall-clock training time and the final loss.
    `eval_fn(model)` (optional) returns the current error against the reference solution; it is only used to draw
    convergence curves and never influences training.
    """
    device = next(model.parameters()).device
    history = {"epoch": [], "loss": [], "error": []}

    def record(epoch: int, loss_value: float) -> None:
        history["epoch"].append(epoch)
        history["loss"].append(loss_value)
        history["error"].append(float(eval_fn(model)) if eval_fn is not None else float("nan"))

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gamma = lr_final_factor ** (1.0 / max(adam_epochs, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    diverged = False
    for epoch in range(1, adam_epochs + 1):
        opt.zero_grad(set_to_none=True)
        loss, _ = loss_fn(model)
        if not math.isfinite(loss.item()):
            diverged = True
            break
        loss.backward()
        opt.step()
        sched.step()
        if epoch == 1 or epoch % log_every == 0:
            record(epoch, loss.item())

    final_loss = float("nan")
    if not diverged and lbfgs_iters > 0:
        backup = copy.deepcopy(model.state_dict())
        loss_before = loss_fn(model)[0].item()
        lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_iters,
                               max_eval=int(lbfgs_iters * 1.25), history_size=50,
                               tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            value, _ = loss_fn(model)
            value.backward()
            return value

        try:
            lb.step(closure)
        except Exception:  # numerical failure inside the line search
            pass
        loss_after = loss_fn(model)[0].item()
        if not math.isfinite(loss_after) or loss_after > loss_before:
            model.load_state_dict(backup)  # never accept a worse model
            loss_after = loss_before
        final_loss = loss_after
        record(adam_epochs + lbfgs_iters, final_loss)

    if not diverged and not math.isfinite(final_loss):
        final_loss = loss_fn(model)[0].item()
        if not history["epoch"] or history["epoch"][-1] != adam_epochs:
            record(adam_epochs, final_loss)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {"history": history, "train_time_s": elapsed, "final_loss": final_loss, "diverged": diverged}
