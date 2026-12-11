"""Figures for the manuscript. Colours follow a fixed categorical order and every series also has its own marker,
so identity never depends on colour alone."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK_SOFT, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
METHOD_STYLE = {  # fixed identity per method across every figure
    "PINN": (SERIES[0], "o"), "PINN (physics + data)": (SERIES[0], "o"),
    "NN regression (data only)": (SERIES[1], "s"),
    "Cubic spline interpolation": (SERIES[2], "^"), "Bicubic interpolation": (SERIES[2], "^"),
    "Polynomial regression (deg 4)": (SERIES[3], "D"),
    "RK4 (fixed step)": (SERIES[1], "s"), "SciPy RK45 (adaptive)": (SERIES[2], "^"),
    "FDM explicit (FTCS)": (SERIES[1], "s"), "FDM Crank-Nicolson": (SERIES[2], "^"),
}


def _style(ax, xlabel=None, ylabel=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", colors=INK_SOFT, length=0, labelsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_SOFT, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_SOFT, fontsize=9)
    ax.title.set_color(INK)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def _legend(ax, **kw):
    return ax.legend(frameon=False, fontsize=8, labelcolor=INK, **kw)


# ----------------------------------------------------------------------------------------------------------------
# Shared figures
# ----------------------------------------------------------------------------------------------------------------
def accuracy_vs_time(df: pd.DataFrame, metric: str, path: Path, title: str):
    """Accuracy/cost trade-off. x = seconds to obtain the solution (solve or train), y = relative L2 error."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for method in df["method"].unique():
        d = df[df["method"] == method]
        color, marker = METHOD_STYLE.get(method, (INK_SOFT, "o"))
        ax.scatter(d["time_s"], d[metric], s=42, color=color, marker=marker, edgecolor="white", linewidth=0.8,
                   label=method, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    _style(ax, "Time to obtain the solution (s, log scale)", f"Relative L2 error ({metric.replace('_', ' ')}, log scale)")
    ax.set_title(title, fontsize=10, loc="left")
    _legend(ax, loc="best")
    return _save(fig, path)


def convergence_curves(histories: dict, prefix: str, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    keys = [k for k in histories if k.startswith(prefix)]
    for i, key in enumerate(sorted(keys)):
        h = histories[key]
        ax.plot(h["epoch"], h["error"], color=SERIES[i % len(SERIES)], linewidth=1.8, label=key.split("|")[-1])
    ax.set_yscale("log")
    _style(ax, "Training iteration (Adam epochs, then L-BFGS)", "Relative L2 error vs reference")
    ax.set_title(title, fontsize=10, loc="left")
    _legend(ax)
    return _save(fig, path)


def noise_summary(df: pd.DataFrame, metric: str, path: Path, title: str):
    """Mean +/- SD of the error versus noise level, one line per method."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    levels = sorted(df["noise_pct"].unique())
    for method in df["method"].unique():
        g = df[df["method"] == method].groupby("noise_pct")[metric]
        mean, sd = g.mean().reindex(levels), g.std(ddof=1).reindex(levels).fillna(0)
        color, marker = METHOD_STYLE.get(method, (INK_SOFT, "o"))
        ax.errorbar(range(len(levels)), mean, yerr=sd, color=color, marker=marker, markersize=7, linewidth=2,
                    markeredgecolor="white", markeredgewidth=1.2, capsize=3, label=method)
    ax.set_xticks(range(len(levels)), [f"{int(v)} %" for v in levels])
    ax.set_yscale("log")
    _style(ax, "Gaussian noise (% of signal standard deviation)", "Relative L2 error (log scale)")
    ax.set_title(title, fontsize=10, loc="left")
    _legend(ax)
    return _save(fig, path)


def hyper_summary(df: pd.DataFrame, metric: str, path: Path, title: str):
    """One panel per activation; lines are network depths; x = number of collocation points."""
    acts = sorted(df["activation"].unique())
    fig, axes = plt.subplots(1, len(acts), figsize=(3.6 * len(acts) + 0.6, 3.9), sharey=True, squeeze=False)
    for ax, act in zip(axes[0], acts):
        d = df[df["activation"] == act]
        for i, layers in enumerate(sorted(d["layers"].unique())):
            g = d[d["layers"] == layers].groupby("n_colloc")[metric]
            med = g.median()
            lo, hi = g.min(), g.max()
            ax.plot(med.index, med.values, color=SERIES[i], marker=MARKERS[i], markersize=6, linewidth=2,
                    markeredgecolor="white", label=f"{layers} hidden layers")
            ax.fill_between(med.index, lo.values, hi.values, color=SERIES[i], alpha=0.15, linewidth=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(0.05, color=INK_SOFT, linewidth=0.8, linestyle=(0, (4, 3)))
        _style(ax, "Collocation points", None)
        ax.set_title(f"{act}", fontsize=10, loc="left")
    axes[0][0].set_ylabel("Relative L2 error (median, range over seeds)", color=INK_SOFT, fontsize=9)
    _legend(axes[0][0], loc="best")
    fig.suptitle(title + "  (dashed line = 5 % failure threshold)", fontsize=10, x=0.01, ha="left", color=INK)
    return _save(fig, path)


# ----------------------------------------------------------------------------------------------------------------
# Projectile
# ----------------------------------------------------------------------------------------------------------------
def projectile_trajectory(sol: dict, path: Path):
    t, ref, pinn = sol["t"], sol["ref"], sol["pinn"]
    t_rk, s_rk = sol["rk4_10__a"], sol["rk4_10__b"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    a1.plot(ref[:, 0], ref[:, 1], color=INK, linewidth=2.4, label="Reference (DOP853, tol 1e-12)")
    a1.plot(pinn[:, 0], pinn[:, 1], color=SERIES[0], linewidth=2, linestyle=(0, (5, 3)), label="PINN")
    a1.scatter(s_rk[:, 0], s_rk[:, 1], color=SERIES[1], marker="s", s=34, edgecolor="white", zorder=3,
               label="RK4, 10 steps")
    _style(a1, "Horizontal distance x (m)", "Height y (m)")
    a1.set_title("Trajectory with quadratic drag", fontsize=10, loc="left")
    _legend(a1, loc="lower center")
    err = np.linalg.norm(pinn[:, :2] - ref[:, :2], axis=1)
    a2.plot(t, np.maximum(err, 1e-12), color=SERIES[0], linewidth=2, label="PINN")
    rk_err = np.linalg.norm(s_rk[:, :2] - ref[np.arange(0, 201, 20), :2], axis=1)
    a2.plot(t_rk, np.maximum(rk_err, 1e-12), color=SERIES[1], marker="s", markersize=5, linewidth=1.6,
            markeredgecolor="white", label="RK4, 10 steps")
    a2.set_yscale("log")
    _style(a2, "Time t (s)", "Position error (m, log scale)")
    a2.set_title("Position error over time", fontsize=10, loc="left")
    _legend(a2)
    return _save(fig, path)


def projectile_noisy_fit(sol: dict, pct: int, path: Path):
    ref = sol["ref_pos"]
    obs = sol[f"obs_{pct}"]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(ref[:, 0], ref[:, 1], color=INK, linewidth=2.4, label="True trajectory")
    for key, label in (("pinn", "PINN (physics + data)"), ("nn", "NN regression (data only)"),
                       ("spline", "Cubic spline interpolation"), ("poly", "Polynomial regression (deg 4)")):
        color, _ = METHOD_STYLE[label]
        arr = sol[f"{key}_{pct}"]
        ax.plot(arr[:, 0], arr[:, 1], color=color, linewidth=1.8, label=label,
                linestyle="-" if key == "pinn" else (0, (5, 2)))
    ax.scatter(obs[:, 1], obs[:, 2], color=INK_SOFT, marker="x", s=40, zorder=4, label=f"Noisy sensors ({pct} %)")
    _style(ax, "Horizontal distance x (m)", "Height y (m)")
    ax.set_title(f"Reconstruction from 10 noisy position sensors, {pct} % noise", fontsize=10, loc="left")
    _legend(ax, loc="lower center")
    return _save(fig, path)


# ----------------------------------------------------------------------------------------------------------------
# Heat
# ----------------------------------------------------------------------------------------------------------------
def heat_fields(sol: dict, path: Path):
    x, t, ref, pinn = sol["x"], sol["t"], sol["ref"], sol["pinn"]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), layout="constrained")
    extent = [x[0], x[-1], t[0], t[-1]]
    vmax = float(ref.max())
    for ax, field, title in ((axes[0], ref, "Exact solution"), (axes[1], pinn, "PINN")):
        im = ax.imshow(field, origin="lower", extent=extent, aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=10, loc="left")
        _style(ax, "Position x", "Time t")
        ax.grid(False)
    cb = fig.colorbar(im, ax=axes[:2], shrink=0.9, pad=0.02)
    cb.set_label("Temperature u", fontsize=9, color=INK_SOFT)
    cb.ax.tick_params(labelsize=8, colors=INK_SOFT)
    err = np.abs(pinn - ref)
    im2 = axes[2].imshow(err, origin="lower", extent=extent, aspect="auto", cmap="Oranges", vmin=0)
    axes[2].set_title("Absolute error |PINN - exact|", fontsize=10, loc="left")
    _style(axes[2], "Position x", "Time t")
    axes[2].grid(False)
    cb2 = fig.colorbar(im2, ax=axes[2], shrink=0.9, pad=0.02)
    cb2.set_label("|error|", fontsize=9, color=INK_SOFT)
    cb2.ax.tick_params(labelsize=8, colors=INK_SOFT)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def heat_profiles(sol: dict, path: Path):
    x, t, ref, pinn = sol["x"], sol["t"], sol["ref"], sol["pinn"]
    xf, uf = sol["ftcs_21__a"], sol["ftcs_21__b"]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for i, j in enumerate((0, 10, 30, 100)):
        ax.plot(x, ref[j], color=INK, linewidth=2.2, alpha=0.9, label="Exact" if i == 0 else None)
        ax.plot(x, pinn[j], color=SERIES[0], linewidth=1.8, linestyle=(0, (5, 3)), label="PINN" if i == 0 else None)
        ax.scatter(xf, uf[j], color=SERIES[1], marker="s", s=22, edgecolor="white", zorder=3,
                   label="FDM explicit, 21 nodes" if i == 0 else None)
        ax.annotate(f"t = {t[j]:.3f}", (x[len(x) // 2], ref[j, len(x) // 2]), textcoords="offset points",
                    xytext=(6, 4), fontsize=8, color=INK_SOFT)
    _style(ax, "Position x (rod length, dimensionless)", "Temperature u")
    ax.set_title("Temperature profiles at four times", fontsize=10, loc="left")
    _legend(ax, loc="upper right")
    return _save(fig, path)


def heat_fdm_convergence(df: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for method in ("FDM explicit (FTCS)", "FDM Crank-Nicolson"):
        d = df[df["method"] == method].copy()
        d["nx"] = d["setting"].str.extract(r"nx=(\d+)").astype(int)
        d = d.sort_values("nx")
        color, marker = METHOD_STYLE[method]
        ax.plot(1.0 / (d["nx"] - 1), d["rel_l2"], color=color, marker=marker, markersize=7, linewidth=2,
                markeredgecolor="white", label=method)
    pinn = df[df["method"] == "PINN"]["rel_l2"]
    if len(pinn):
        ax.axhline(pinn.mean(), color=SERIES[0], linewidth=2, linestyle=(0, (5, 3)), label="PINN (mean over seeds)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _style(ax, "Grid spacing dx (log scale)", "Relative L2 error (log scale)")
    ax.set_title("Finite-difference convergence versus the PINN", fontsize=10, loc="left")
    _legend(ax)
    return _save(fig, path)


def heat_noisy_fit(sol: dict, pct: int, path: Path):
    x, t, ref = sol["x"], sol["t"], sol["ref"]
    obs = sol[f"obs_{pct}"]
    times = np.unique(obs[:, 1])
    target = times[np.abs(times - 0.3 * t[-1]).argmin()]   # the sensor time closest to 30 % of the run
    j = int(np.abs(t - target).argmin())
    sel = obs[np.isclose(obs[:, 1], target)]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(x, ref[j], color=INK, linewidth=2.4, label="True temperature")
    for key, label in (("pinn", "PINN (physics + data)"), ("nn", "NN regression (data only)"),
                       ("interp", "Bicubic interpolation")):
        color, _ = METHOD_STYLE[label]
        ax.plot(x, sol[f"{key}_{pct}"][j], color=color, linewidth=1.8, label=label,
                linestyle="-" if key == "pinn" else (0, (5, 2)))
    ax.scatter(sel[:, 0], sel[:, 2], color=INK_SOFT, marker="x", s=46, zorder=4, label="Noisy sensor readings")
    _style(ax, "Position x (rod length, dimensionless)", "Temperature u")
    ax.set_title(f"Profile at t = {target:.3f} from 40 sensor readings, {pct} % noise", fontsize=10, loc="left")
    _legend(ax, loc="upper right")
    return _save(fig, path)


# ----------------------------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------------------------
def make_all(results_dir: str | Path, figures_dir: str | Path | None = None) -> list[Path]:
    rd = Path(results_dir)
    fd = Path(figures_dir) if figures_dir else rd / "figures"
    written: list[Path] = []
    for system, metric in (("projectile", "rel_l2_pos"), ("heat", "rel_l2")):
        hist_path = rd / f"{system}_histories.json"
        histories = json.loads(hist_path.read_text()) if hist_path.exists() else {}
        clean_csv, noisy_csv, hyper_csv = (rd / f"{system}_{k}.csv" for k in ("clean", "noisy", "hyper"))
        if clean_csv.exists():
            clean = pd.read_csv(clean_csv)
            written.append(accuracy_vs_time(clean, metric, fd / f"{system}_accuracy_vs_time.png",
                                            f"{system.capitalize()}: accuracy versus time to solution"))
            if histories:
                written.append(convergence_curves(histories, f"{system}_clean|method=PINN",
                                                  fd / f"{system}_convergence.png",
                                                  f"{system.capitalize()}: PINN training convergence"))
            sol = dict(np.load(rd / f"{system}_clean_solutions.npz", allow_pickle=True))
            if system == "projectile":
                written.append(projectile_trajectory(sol, fd / "projectile_trajectory.png"))
            else:
                written.append(heat_fields(sol, fd / "heat_fields.png"))
                written.append(heat_profiles(sol, fd / "heat_profiles.png"))
                written.append(heat_fdm_convergence(clean, fd / "heat_fdm_convergence.png"))
        if noisy_csv.exists():
            noisy = pd.read_csv(noisy_csv)
            written.append(noise_summary(noisy, metric, fd / f"{system}_noise.png",
                                         f"{system.capitalize()}: error versus sensor noise"))
            sol = dict(np.load(rd / f"{system}_noisy_solutions.npz", allow_pickle=True))
            if system == "projectile":
                written.append(projectile_noisy_fit(sol, 10, fd / "projectile_noisy_fit.png"))
            else:
                written.append(heat_noisy_fit(sol, 10, fd / "heat_noisy_fit.png"))
        if hyper_csv.exists():
            hyper = pd.read_csv(hyper_csv)
            written.append(hyper_summary(hyper, metric, fd / f"{system}_hyperparameters.png",
                                         f"{system.capitalize()}: effect of depth, activation and collocation points"))
    return written
