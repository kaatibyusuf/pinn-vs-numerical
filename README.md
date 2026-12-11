# PINNs vs classical numerical solvers: damped projectile motion and 1D heat transfer

Comparison of a Physics-Informed Neural Network (PINN, PyTorch) against Runge-Kutta and finite-difference solvers on

1. **2D projectile motion with quadratic air drag** (ODE system), and
2. **1D transient heat conduction in a rod** (PDE, exact solution known).

It covers accuracy (MSE and relative L2), time, robustness to 5 % / 10 % sensor noise, and the effect of depth,
activation function (Tanh vs ReLU) and collocation-point density.

## Layout

| Path | Content |
|---|---|
| `pinnlab/projectile.py`, `heat.py` | Physics, RK4, SciPy RK45/DOP853, explicit FTCS, Crank-Nicolson, exact solution |
| `pinnlab/pinn_projectile.py`, `pinn_heat.py` | PINN and data-only networks (loss built with `torch.autograd`) |
| `pinnlab/experiments.py` | Clean, noisy and hyper-parameter experiments; the `quick` and `full` profiles |
| `pinnlab/plots.py` | Figures |
| `run_experiments.py` | Command-line runner |
| `notebooks/` | Three Colab-ready notebooks (projectile, heat, hyper-parameters) |
| `tools/make_tables.py` | CSV to LaTeX/Markdown tables for the paper |
| `tests/` | Unit tests of the classical solvers |
| `paper/` | IEEE manuscript skeleton and references |
| `results/quick/` | Output of the quick profile (pipeline check, **not** for the paper) |

## Problems

**Projectile.** `dx/dt = vx, dy/dt = vy, dvx/dt = -k|v|vx, dvy/dt = -g - k|v|vy`; g = 9.81, k = 0.01 1/m, v0 = 30 m/s at 45 degrees,
t in [0, 2.5] s. Reference: SciPy DOP853, tolerance 1e-12. The network maps time to the four (scaled) state variables.

**Heat.** `u_t = u_xx` on [0, 1], u = 0 at both ends, `u(x,0) = sin(pi x) + 0.5 sin(3 pi x)`, t in [0, 0.2]. The exact solution is
`exp(-pi^2 t) sin(pi x) + 0.5 exp(-9 pi^2 t) sin(3 pi x)`. Dimensionless: for a rod of length L and diffusivity D use `t = D time / L^2`.

## Run it

```powershell
cd C:\Users\owner\Downloads\pinn-vs-numerical
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q tests                                   # classical solver tests (a few seconds)
python run_experiments.py --system all --profile quick      # pipeline check, about 10-20 CPU minutes
python run_experiments.py --system all --profile full       # numbers for the manuscript (see below)
python -c "from pinnlab import plots; plots.make_all('results/full')"
python tools\make_tables.py --results results/full --out paper/tables
```

`full` uses 10,000 / 8,000 Adam epochs plus 1,000 L-BFGS iterations, 5 seeds, 10 / 5 noise realisations and a 3 x 2 x 4 hyper-parameter
grid with 3 seeds per cell. On Google Colab, upload the folder (or push it to GitHub and set `REPO_URL` in the notebooks), open a notebook,
set `PROFILE = "full"` and run all cells. Results land in `results/full/` (or `results/notebook/` from the notebooks).
Plan on several hours for the full profile; the hyper-parameter grid dominates.

## Design decisions (state them in the paper)

- **Fair data access.** Data-only baselines (NN regression, splines, polynomial) additionally receive the known initial and boundary
  values; the PINN receives them through its initial/boundary loss.
- **Noise model.** Gaussian, standard deviation = noise percentage x standard deviation of the clean sensor signal.
- **Timing.** Classical solvers: median of repeated runs. PINN: wall-clock training time; inference time reported separately.
- **Failure.** A neural run fails when its relative L2 error exceeds 5 %.
- **FDM.** Explicit FTCS uses r = 0.2 on every grid so refinement shows the true second-order behaviour; Crank-Nicolson uses dt = 0.1 dx (never larger than T/100, the snapshot spacing), so both schemes are limited by space, not time.
- **ReLU.** A ReLU network has zero second derivative almost everywhere, so it cannot represent the diffusion term. The hyper-parameter
  study checks whether this theoretical limit appears in practice.

## Quick-profile results (pipeline check, 2 seeds, CPU)

Produced by `python run_experiments.py --system all --profile quick` (2,000 Adam + 200 L-BFGS iterations). They show the pipeline works and
what to expect; the paper needs the `full` profile. Files: `results/quick/` (CSV, figures, LaTeX tables, `tables/summary.md`).

| Test | Result |
|---|---|
| Projectile, clean | RK4 with 10 steps: relative L2 2.5e-6 in 0.2 ms. PINN: 3.9e-4 after about 8 s of training. The classical solver wins by about 2 orders of magnitude in accuracy (more with finer steps) and 4-5 in time. |
| Heat, clean | Explicit FDM 101 nodes: 2.0e-5 in 17 ms; Crank-Nicolson 101 nodes: 4.6e-5 in 3 ms. PINN: 4.9e-3 after about 27 s. Once trained, a PINN evaluates the full 101 x 101 grid in about 3 ms. |
| Projectile, 10 % noise | PINN 0.0094, polynomial regression 0.0246, NN regression 0.0338, cubic spline 0.0459 (lower is better). |
| Heat, 10 % noise | PINN 0.0053, bicubic interpolation 0.0542, NN regression 0.0663. The PINN error barely changes with noise because the physics averages it out. |
| Activation | Tanh works. ReLU fails on the heat equation (relative L2 above 100 %, every run) because its second derivative is zero, and is roughly 25-70x worse than Tanh on the projectile ODE. |
| Depth | Heat PINN: 4 hidden layers reach 0.5-0.8 % error; 2 hidden layers sit at 6-8 % and fail the 5 % threshold in 3 of 4 runs. |

Read these as a sanity check, not as final numbers: only 2 seeds per cell and short training.

## Status

Tested here: the classical solvers (unit tests, convergence orders 4 and 2), the PINNs and the full `quick` profile on CPU, figure and table
generation. Not tested here: the `full` profile and GPU runs (a GPU runtime is optional; the networks are small).
