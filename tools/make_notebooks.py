#!/usr/bin/env python3
"""Regenerates the three Colab-ready notebooks in notebooks/. Run from the project root: python tools/make_notebooks.py"""
from pathlib import Path

import nbformat as nbf

SETUP = '''# --- Setup (works locally and on Google Colab) ---
import os, sys, subprocess
REPO_URL = "https://github.com/kaatibyusuf/pinn-vs-numerical"   # TODO: replace once you have pushed the repository
if not os.path.exists("pinnlab"):
    if os.path.exists("../pinnlab"):
        os.chdir("..")                                                # running from notebooks/ inside the repo
    else:
        subprocess.run(["git", "clone", REPO_URL, "pinn-vs-numerical"], check=True)
        os.chdir("pinn-vs-numerical")
sys.path.insert(0, os.getcwd())

import torch, pandas as pd, numpy as np
from IPython.display import Image, display
from pinnlab import experiments as ex
from pinnlab import plots
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROFILE = "quick"      # "quick" (about 10 min) checks everything; switch to "full" for the numbers in the paper
print("device:", DEVICE, "| profile:", PROFILE)'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    n.cells = cells
    return n


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

projectile = nb([
    md("# 01 - Damped projectile motion: PINN vs Runge-Kutta\n\n"
       "ODE system with quadratic air drag: `dvx/dt = -k|v|vx`, `dvy/dt = -g - k|v|vy`. "
       "The classical baseline is Runge-Kutta (own RK4 and SciPy RK45); the reference is SciPy DOP853 at 1e-12 tolerance.\n\n"
       "Runtime: Runtime > Change runtime type > T4 GPU is optional; these networks are small and run well on CPU."),
    code(SETUP),
    md("## 1. Clean-data comparison (objective 3: accuracy and time)"),
    code('cfg = ex.PROFILES[PROFILE]["projectile"]\nstore, hist = {}, {}\n'
         'clean = pd.DataFrame(ex.projectile_clean(cfg, DEVICE, store, hist))\n'
         'clean[["method", "setting", "mse_pos", "rel_l2_pos", "time_s", "inference_s"]]'),
    code('from pathlib import Path\nfig = Path("results/notebook"); fig.mkdir(parents=True, exist_ok=True)\n'
         'sol = {k: np.asarray(v) if not isinstance(v, tuple) else None for k, v in store.items()}\n'
         'sol["rk4_10__a"], sol["rk4_10__b"] = store["rk4_10"]\n'
         'display(Image(str(plots.projectile_trajectory(sol, fig / "projectile_trajectory.png"))))\n'
         'display(Image(str(plots.accuracy_vs_time(clean, "rel_l2_pos", fig / "projectile_accuracy_time.png", "Projectile: accuracy versus time"))))\n'
         'display(Image(str(plots.convergence_curves(hist, "projectile_clean|method=PINN", fig / "projectile_convergence.png", "PINN training convergence"))))'),
    md("## 2. Noisy sensors: 5 % and 10 % Gaussian noise (objective 3: robustness)"),
    code('store_n = {}\nnoisy = pd.DataFrame(ex.projectile_noisy(cfg, DEVICE, store_n, hist))\n'
         'noisy.groupby(["noise_pct", "method"])["rel_l2_pos"].agg(["mean", "std"]).round(5)'),
    code('display(Image(str(plots.noise_summary(noisy, "rel_l2_pos", fig / "projectile_noise.png", "Projectile: error versus sensor noise"))))\n'
         'display(Image(str(plots.projectile_noisy_fit({k: np.asarray(v) for k, v in store_n.items()}, 10, fig / "projectile_noisy_fit.png"))))'),
    md("## 3. Save the tables"),
    code('clean.to_csv(fig / "projectile_clean.csv", index=False); noisy.to_csv(fig / "projectile_noisy.csv", index=False)'),
])

heat = nb([
    md("# 02 - 1D transient heat conduction: PINN vs finite differences\n\n"
       "`u_t = alpha u_xx` on a rod with both ends held at zero and initial profile `sin(pi x) + 0.5 sin(3 pi x)`. "
       "The exact solution is known, so every method is scored against it. Baselines: explicit FTCS and Crank-Nicolson."),
    code(SETUP),
    md("## 1. Clean-data comparison"),
    code('cfg = ex.PROFILES[PROFILE]["heat"]\nstore, hist = {}, {}\n'
         'clean = pd.DataFrame(ex.heat_clean(cfg, DEVICE, store, hist))\n'
         'clean[["method", "setting", "mse", "rel_l2", "time_s", "inference_s"]]'),
    code('from pathlib import Path\nfig = Path("results/notebook"); fig.mkdir(parents=True, exist_ok=True)\n'
         'sol = {k: np.asarray(v) for k, v in store.items() if not isinstance(v, tuple)}\n'
         'sol["ftcs_21__a"], sol["ftcs_21__b"] = store["ftcs_21"]\n'
         'display(Image(str(plots.heat_fields(sol, fig / "heat_fields.png"))))\n'
         'display(Image(str(plots.heat_profiles(sol, fig / "heat_profiles.png"))))\n'
         'display(Image(str(plots.heat_fdm_convergence(clean, fig / "heat_fdm_convergence.png"))))\n'
         'display(Image(str(plots.accuracy_vs_time(clean, "rel_l2", fig / "heat_accuracy_time.png", "Heat: accuracy versus time"))))\n'
         'display(Image(str(plots.convergence_curves(hist, "heat_clean|method=PINN", fig / "heat_convergence.png", "PINN training convergence"))))'),
    md("## 2. Noisy sensors: 5 % and 10 % Gaussian noise"),
    code('store_n = {}\nnoisy = pd.DataFrame(ex.heat_noisy(cfg, DEVICE, store_n, hist))\n'
         'noisy.groupby(["noise_pct", "method"])["rel_l2"].agg(["mean", "std"]).round(5)'),
    code('display(Image(str(plots.noise_summary(noisy, "rel_l2", fig / "heat_noise.png", "Heat: error versus sensor noise"))))\n'
         'display(Image(str(plots.heat_noisy_fit({k: np.asarray(v) for k, v in store_n.items()}, 10, fig / "heat_noisy_fit.png"))))'),
    code('clean.to_csv(fig / "heat_clean.csv", index=False); noisy.to_csv(fig / "heat_noisy.csv", index=False)'),
])

hyper = nb([
    md("# 03 - Hyper-parameter study (objective 4)\n\n"
       "How do depth, activation function (Tanh vs ReLU) and collocation-point density affect PINN accuracy and training stability?\n\n"
       "Note on ReLU: its second derivative is zero almost everywhere, so a ReLU network cannot represent the diffusion term "
       "`u_xx` of the heat equation. The experiment tests whether that theoretical limit shows up in practice."),
    code(SETUP),
    code('rows_p = ex.projectile_hyper(ex.PROFILES[PROFILE]["projectile"], DEVICE, {})\n'
         'rows_h = ex.heat_hyper(ex.PROFILES[PROFILE]["heat"], DEVICE, {})\n'
         'hp, hh = pd.DataFrame(rows_p), pd.DataFrame(rows_h)\n'
         'summary = lambda d, m: d.groupby(["activation", "layers", "n_colloc"]).agg(error_median=(m, "median"), error_max=(m, "max"), '
         'failures=("failed", "sum"), runs=("seed", "count"), train_s=("time_s", "mean")).round(5)\n'
         'summary(hp, "rel_l2_pos")'),
    code('summary(hh, "rel_l2")'),
    code('from pathlib import Path\nfig = Path("results/notebook"); fig.mkdir(parents=True, exist_ok=True)\n'
         'display(Image(str(plots.hyper_summary(hp, "rel_l2_pos", fig / "projectile_hyper.png", "Projectile"))))\n'
         'display(Image(str(plots.hyper_summary(hh, "rel_l2", fig / "heat_hyper.png", "Heat"))))\n'
         'hp.to_csv(fig / "projectile_hyper.csv", index=False); hh.to_csv(fig / "heat_hyper.csv", index=False)'),
])

out = Path(__file__).resolve().parent.parent / "notebooks"
out.mkdir(exist_ok=True)
for name, book in (("01_projectile.ipynb", projectile), ("02_heat_conduction.ipynb", heat), ("03_hyperparameters.ipynb", hyper)):
    nbf.write(book, out / name)
    print("wrote", out / name)
