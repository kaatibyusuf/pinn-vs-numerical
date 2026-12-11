"""Small shared helpers: metrics, timing, noise, seeding."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch


def mse(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean((np.asarray(pred) - np.asarray(ref)) ** 2))


def rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    """Relative L2 error ||pred - ref||_2 / ||ref||_2."""
    pred, ref = np.asarray(pred), np.asarray(ref)
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def median_time(fn: Callable[[], object], repeat: int = 20, warmup: int = 2) -> float:
    """Median wall-clock seconds of fn() over `repeat` calls (after `warmup` unmeasured calls)."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


def add_noise(values: np.ndarray, percent: float, rng: np.random.Generator) -> np.ndarray:
    """Add zero-mean Gaussian noise whose standard deviation is `percent`% of the signal's standard deviation."""
    values = np.asarray(values, dtype=float)
    if percent <= 0:
        return values.copy()
    sigma = (percent / 100.0) * values.std()
    return values + rng.normal(0.0, sigma, size=values.shape)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
