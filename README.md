# PINNs vs classical numerical solvers: damped projectile motion and 1D heat transfer

Code, data and manuscript for the study **Comparative Evaluation of Physics-Informed Neural Networks (PINNs) and Classical Numerical Solvers for Damped Projectile Motion and 1D Heat Transfer**.

Author: Abdulsamad Olohuntosin Yusuf, Software Engineering, School of Computing, Miva Open University, Abuja, Nigeria (y.abdulsamad8404@miva.edu.ng).

A PINN (PyTorch) is compared with Runge-Kutta and finite-difference solvers on two problems:

1. 2D projectile motion with quadratic air drag (ODE system)
2. 1D transient heat conduction in a rod (PDE with a known exact solution)

The study measures accuracy (MSE and relative L2 error), computing time, robustness to 5 % and 10 % sensor noise, and the effect of network depth, activation function (tanh, ReLU) and collocation-point count.

## Results (full profile)

| Test | Outcome |
|---|---|
| Projectile, clean data | RK4 with 5 steps: relative L2 error 4.4e-5 in 0.17 ms. PINN: 3.8e-4 (mean of 5 seeds) after about 59 s of training. |
| Heat, clean data | Crank-Nicolson, 101 nodes: 4.6e-5. FTCS, 101 nodes: 2.0e-5. PINN: 4.5e-4 (mean of 5 seeds) after about 171 s of training. |
| Projectile, 10 % noise | PINN 9.1e-3, polynomial regression 3.3e-2, NN regression 4.1e-2, cubic spline 4.9e-2. The PINN was better than every baseline in 10 of 10 noise draws at 5 % and at 10 %. |
| Heat, 10 % noise | PINN 1.9e-3, NN regression 5.5e-2, bicubic interpolation 5.7e-2. The PINN was better in 5 of 5 noise draws at 5 % and at 10 %. |
| Activation | tanh: 0 of 72 runs failed. ReLU: 36 of 36 heat runs failed and 4 of 36 projectile runs failed. A run fails when its relative L2 error exceeds 5 %. |
| Depth and collocation points | The best heat setting was 4 hidden layers with 5000 points (median error 3.8e-4). Four-layer heat medians fall from 2.9e-3 (500 points) to 3.8e-4 (5000 points). |

Classical solvers are more accurate and faster on clean data. The PINN is more accurate when only a few noisy sensor readings are available. All numbers are computed from `results/full/`.

## Layout

| Path | Content |
|---|---|
| `pinnlab/projectile.py`, `heat.py` | Physics, RK4, SciPy RK45 and DOP853, FTCS, Crank-Nicolson, exact solution |
| `pinnlab/pinn_projectile.py`, `pinn_heat.py` | PINN and data-only networks (losses built with `torch.autograd`) |
| `pinnlab/experiments.py` | Clean, noisy and hyper-parameter experiments and their profiles |
| `pinnlab/plots.py` | Figures |
| `run_experiments.py` | Command-line runner |
| `notebooks/` | Colab notebooks for the projectile, heat and hyper-parameter experiments |
| `tools/` | Table and notebook generators |
| `tests/` | Unit tests for the classical solvers |
| `results/full/` | CSV, JSON and NPZ output of the full profile used in the paper |
| `results/quick/` | Output of the quick profile (pipeline check only) |
| `paper/` | Manuscript sources, figures, bibliography and build scripts |

## Problems

**Projectile.** `dx/dt = vx, dy/dt = vy, dvx/dt = -k|v|vx, dvy/dt = -g - k|v|vy` with g = 9.81, k = 0.01 1/m, v0 = 30 m/s at 45 degrees, t in [0, 2.5] s. Reference: SciPy DOP853, tolerance 1e-12.

**Heat.** `u_t = u_xx` on [0, 1], u = 0 at both ends, `u(x,0) = sin(pi x) + 0.5 sin(3 pi x)`, t in [0, 0.2]. Exact solution: `exp(-pi^2 t) sin(pi x) + 0.5 exp(-9 pi^2 t) sin(3 pi x)`. For a rod of length L and diffusivity D, use `t = D time / L^2`.

## Run the experiments

```powershell
cd C:\Users\owner\Downloads\pinn-vs-numerical
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q tests
python run_experiments.py --system all --profile quick
python run_experiments.py --system all --profile full
python -c "from pinnlab import plots; plots.make_all('results/full')"
python tools\make_tables.py --results results/full --out paper/tables
```

The full profile uses 10,000 (projectile) and 8,000 (heat) Adam epochs plus 1,000 L-BFGS iterations, 5 seeds, 10 (projectile) and 5 (heat) noise draws, and a 3 x 2 x 4 hyper-parameter grid with 3 seeds per cell. It takes several hours; the hyper-parameter grid dominates. A single stage can be run with `--stages`, for example `--stages hyper`.

On Google Colab, open a notebook from `notebooks/`, set `PROFILE = "full"` and run all cells.

## Build the paper

```powershell
cd paper
pip install -r requirements-paper.txt
python make_results.py --results ../results/full
python build.py
python build_ieee.py
```

`pandoc` and a LaTeX distribution (MiKTeX or TeX Live) are required. `build.py` writes the single-column PDF, DOCX and LaTeX; `build_ieee.py` writes the two-column IEEE version. Output goes to `paper/build/`.

## Method notes

- **Data access.** Data-only baselines (NN regression, splines, polynomial) also receive the known initial and boundary values. The PINN receives them through its initial and boundary loss.
- **Noise.** Gaussian, with standard deviation equal to the noise percentage times the standard deviation of the clean sensor signal.
- **Timing.** Classical solvers: median of repeated runs. PINN: wall-clock training time, with inference time reported separately.
- **Failure.** A neural run fails when its relative L2 error exceeds 5 %.
- **Finite differences.** FTCS uses r = 0.2 on every grid. Crank-Nicolson uses dt = 0.1 dx, never larger than T/100.
- **Hardware.** The full results were produced on CPU with one thread (torch 2.14.1, Python 3.13).

## Citation

Yusuf, A. O. (2026). *Comparative Evaluation of Physics-Informed Neural Networks (PINNs) and Classical Numerical Solvers for Damped Projectile Motion and 1D Heat Transfer.* Preprint. Code: https://github.com/kaatibyusuf/pinn-vs-numerical
