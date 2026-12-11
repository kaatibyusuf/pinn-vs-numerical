"""Experiment suite: clean comparison, noisy-sensor test and hyper-parameter study for both systems.

Every function returns a list of row dictionaries; run_experiments.py turns them into CSV files.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline

from .heat import (HeatParams, crank_nicolson, exact, ftcs, heat_metrics, snapshot_times)
from .pinn_heat import train_heat
from .pinn_projectile import train_projectile
from .projectile import (ProjectileParams, projectile_metrics, reference_solution, rk4, scipy_rk45)
from .utils import add_noise, median_time

# ----------------------------------------------------------------------------------------------------------------
# Profiles. "quick" finishes in about 20 CPU-minutes and is meant for checking the pipeline; "full" is the
# configuration for the manuscript (run it on Colab / a GPU runtime or overnight on a laptop).
# ----------------------------------------------------------------------------------------------------------------
PROFILES = {
    "smoke": {  # seconds-long run used only to test that code and notebooks execute; numbers are meaningless
        "projectile": dict(adam=30, lbfgs=0, seeds=1, noise_seeds=1, log_every=10,
                           hyper=dict(layers=[2], acts=["tanh", "relu"], colloc=[50], seeds=1)),
        "heat": dict(adam=30, lbfgs=0, seeds=1, noise_seeds=1, log_every=10,
                     hyper=dict(layers=[2], acts=["tanh", "relu"], colloc=[200], seeds=1)),
    },
    "quick": {
        "projectile": dict(adam=2000, lbfgs=200, seeds=2, noise_seeds=3, log_every=100,
                           hyper=dict(layers=[2, 4], acts=["tanh", "relu"], colloc=[50, 200], seeds=2)),
        "heat": dict(adam=2000, lbfgs=200, seeds=2, noise_seeds=2, log_every=100,
                     hyper=dict(layers=[2, 4], acts=["tanh", "relu"], colloc=[500, 2000], seeds=2)),
    },
    "full": {
        "projectile": dict(adam=10000, lbfgs=1000, seeds=5, noise_seeds=10, log_every=200,
                           hyper=dict(layers=[2, 4, 6], acts=["tanh", "relu"], colloc=[50, 100, 200, 500], seeds=3)),
        "heat": dict(adam=8000, lbfgs=1000, seeds=5, noise_seeds=5, log_every=200,
                     hyper=dict(layers=[2, 4, 6], acts=["tanh", "relu"], colloc=[500, 1000, 2000, 5000], seeds=3)),
    },
}
NOISE_LEVELS = [0, 5, 10]  # percent of the signal's standard deviation
DEFAULT_ARCH = {"projectile": dict(hidden_layers=4, width=32, n_colloc=200),
                "heat": dict(hidden_layers=4, width=50, n_colloc=2000)}
FAILURE_THRESHOLD = 0.05  # a run counts as "failed" when the relative L2 error exceeds 5 %


def _hist_key(prefix: str, **kw) -> str:
    return prefix + "|" + "|".join(f"{k}={v}" for k, v in kw.items())


# ================================================================================================================
# Projectile
# ================================================================================================================
def projectile_grid(p: ProjectileParams) -> np.ndarray:
    return np.linspace(0.0, p.T, 201)


def projectile_clean(cfg: dict, device: str | None, store: dict, histories: dict) -> list[dict]:
    p = ProjectileParams()
    t_eval = projectile_grid(p)
    ref = reference_solution(p, t_eval)
    rows = []

    for n in (5, 10, 20, 40, 100, 200):
        t, s = rk4(p, n)
        idx = np.arange(0, 201, 200 // n)
        rows.append(dict(system="projectile", method="RK4 (fixed step)", setting=f"{n} steps",
                         **projectile_metrics(p, s, ref[idx]),
                         time_s=median_time(lambda n=n: rk4(p, n)), inference_s=np.nan, work=4 * n))
        if n == 10:
            store["rk4_10"] = (t, s)
    for rtol in (1e-3, 1e-6, 1e-9):
        s, nfev = scipy_rk45(p, t_eval, rtol)
        rows.append(dict(system="projectile", method="SciPy RK45 (adaptive)", setting=f"rtol={rtol:g}",
                         **projectile_metrics(p, s, ref),
                         time_s=median_time(lambda r=rtol: scipy_rk45(p, t_eval, r)), inference_s=np.nan, work=nfev))

    arch = DEFAULT_ARCH["projectile"]
    for seed in range(cfg["seeds"]):
        model, res = train_projectile(p, activation="tanh", adam_epochs=cfg["adam"], lbfgs_iters=cfg["lbfgs"],
                                      seed=seed, device=device, eval_t=t_eval, eval_ref=ref,
                                      log_every=cfg["log_every"], **arch)
        pred = model.predict(t_eval)
        rows.append(dict(system="projectile", method="PINN", setting=f"seed={seed}", seed=seed,
                         **projectile_metrics(p, pred, ref), time_s=res["train_time_s"],
                         inference_s=model.inference_time(t_eval), final_loss=res["final_loss"]))
        histories[_hist_key("projectile_clean", method="PINN", seed=seed)] = res["history"]
        if seed == 0:
            store.update(t=t_eval, ref=ref, pinn=pred)
    return rows


def projectile_noisy(cfg: dict, device: str | None, store: dict, histories: dict) -> list[dict]:
    p = ProjectileParams()
    t_eval = projectile_grid(p)
    ref = reference_solution(p, t_eval)
    t_obs = np.linspace(0.05 * p.T, p.T, 10)
    clean_obs = reference_solution(p, t_obs)[:, :2]
    arch = DEFAULT_ARCH["projectile"]
    rows = []

    for pct in NOISE_LEVELS:
        for ns in range(cfg["noise_seeds"]):
            rng = np.random.default_rng(10_000 * (pct + 1) + ns)
            noisy = np.stack([add_noise(clean_obs[:, j], pct, rng) for j in range(2)], axis=1)
            base = dict(system="projectile", noise_pct=pct, noise_seed=ns)
            # The data-only baselines also receive the known launch position (0, 0) at t = 0.
            t_aug = np.concatenate([[0.0], t_obs])
            pos_aug = np.vstack([[0.0, 0.0], noisy])

            def score(pos_pred):
                full = np.zeros((len(t_eval), 4))
                full[:, :2] = pos_pred
                full_ref = ref.copy()
                full[:, 2:] = full_ref[:, 2:]  # velocities are not compared in this test
                m = projectile_metrics(p, full, full_ref)
                return {"mse_pos": m["mse_pos"], "rel_l2_pos": m["rel_l2_pos"]}

            model, res = train_projectile(p, activation="tanh", adam_epochs=cfg["adam"], lbfgs_iters=cfg["lbfgs"],
                                          data={"t": t_obs, "pos": noisy}, seed=ns, device=device,
                                          log_every=cfg["log_every"], **arch)
            rows.append(dict(base, method="PINN (physics + data)", **score(model.predict(t_eval)[:, :2]),
                             time_s=res["train_time_s"]))
            if ns == 0:
                store[f"pinn_{pct}"] = model.predict(t_eval)[:, :2]

            model, res = train_projectile(p, activation="tanh", adam_epochs=cfg["adam"], lbfgs_iters=cfg["lbfgs"],
                                          use_physics=False, data={"t": t_aug, "pos": pos_aug}, seed=ns,
                                          device=device, log_every=cfg["log_every"], **arch)
            rows.append(dict(base, method="NN regression (data only)", **score(model.predict(t_eval)[:, :2]),
                             time_s=res["train_time_s"]))
            if ns == 0:
                store[f"nn_{pct}"] = model.predict(t_eval)[:, :2]

            t0 = time.perf_counter()
            spline = np.stack([CubicSpline(t_aug, pos_aug[:, j])(t_eval) for j in range(2)], axis=1)
            rows.append(dict(base, method="Cubic spline interpolation", **score(spline),
                             time_s=time.perf_counter() - t0))
            if ns == 0:
                store[f"spline_{pct}"] = spline

            t0 = time.perf_counter()
            poly = np.stack([np.polyval(np.polyfit(t_aug, pos_aug[:, j], 4), t_eval) for j in range(2)], axis=1)
            rows.append(dict(base, method="Polynomial regression (deg 4)", **score(poly),
                             time_s=time.perf_counter() - t0))
            if ns == 0:
                store[f"poly_{pct}"] = poly
                store[f"obs_{pct}"] = np.column_stack([t_obs, noisy])
    store["t_eval"], store["ref_pos"] = t_eval, ref[:, :2]
    return rows


def projectile_hyper(cfg: dict, device: str | None, histories: dict) -> list[dict]:
    p = ProjectileParams()
    t_eval = projectile_grid(p)
    ref = reference_solution(p, t_eval)
    h = cfg["hyper"]
    width = DEFAULT_ARCH["projectile"]["width"]
    rows = []
    for layers, act, ncol in itertools.product(h["layers"], h["acts"], h["colloc"]):
        for seed in range(h["seeds"]):
            model, res = train_projectile(p, hidden_layers=layers, width=width, activation=act, n_colloc=ncol,
                                          adam_epochs=cfg["adam"], lbfgs_iters=cfg["lbfgs"], seed=seed,
                                          device=device, eval_t=t_eval, eval_ref=ref, log_every=cfg["log_every"])
            m = projectile_metrics(p, model.predict(t_eval), ref)
            rows.append(dict(system="projectile", layers=layers, activation=act, n_colloc=ncol, seed=seed,
                             **m, time_s=res["train_time_s"], final_loss=res["final_loss"],
                             failed=bool(not np.isfinite(m["rel_l2_pos"]) or m["rel_l2_pos"] > FAILURE_THRESHOLD)))
            histories[_hist_key("projectile_hyper", layers=layers, act=act, ncol=ncol, seed=seed)] = res["history"]
    return rows


# ================================================================================================================
# Heat conduction
# ================================================================================================================
def heat_grid(p: HeatParams) -> tuple[np.ndarray, np.ndarray]:
    return np.linspace(0.0, 1.0, 101), snapshot_times(p)


def heat_clean(cfg: dict, device: str | None, store: dict, histories: dict) -> list[dict]:
    p = HeatParams()
    x, t = heat_grid(p)
    ref = exact(p, x, t)
    rows = []

    for name, scheme in (("FDM explicit (FTCS)", ftcs), ("FDM Crank-Nicolson", crank_nicolson)):
        for nx in (11, 21, 51, 101):
            out = scheme(p, nx)
            m = heat_metrics(out["U"], exact(p, out["x"], out["t"]))
            rows.append(dict(system="heat", method=name, setting=f"nx={nx}", **m,
                             time_s=median_time(lambda s=scheme, n=nx: s(p, n), repeat=5, warmup=1),
                             inference_s=np.nan, work=out["n_steps"]))
            if nx == 21:
                store[f"{'ftcs' if scheme is ftcs else 'cn'}_21"] = (out["x"], out["U"])

    arch = DEFAULT_ARCH["heat"]
    for seed in range(cfg["seeds"]):
        model, res = train_heat(p, activation="tanh", adam_epochs=cfg["adam"], lbfgs_iters=cfg["lbfgs"], seed=seed,
                                device=device, eval_x=x[::4], eval_t=t[::4], log_every=cfg["log_every"], **arch)
        pred = model.predict_grid(x, t)
        rows.append(dict(system="heat", method="PINN", setting=f"seed={seed}", seed=seed,
                         **heat_metrics(pred, ref), time_s=res["train_time_s"],
                         inference_s=model.inference_time(x, t), final_loss=res["final_loss"]))
        histories[_hist_key("heat_clean", method="PINN", seed=seed)] = res["history"]
        if seed == 0:
            store.update(x=x, t=t, ref=ref, pinn=pred)
    return rows


def heat_noisy(cfg: dict, device: str | None, store: dict, histories: dict) -> list[dict]:
    p = HeatParams()
    x, t = heat_grid(p)
    ref = exact(p, x, t)
    sensors_x = np.array([0.2, 0.35, 0.5, 0.65, 0.8])
    times = np.linspace(0.1 * p.T, p.T, 8)
    xx, tt = np.meshgrid(sensors_x, times)
    clean_u = exact(p, sensors_x, times)  # (8, 5)
    arch = DEFAULT_ARCH["heat"]
    rows = []

    for pct in NOISE_LEVELS:
        for ns in range(cfg["noise_seeds"]):
            rng = np.random.default_rng(20_000 * (pct + 1) + ns)
            noisy_u = add_noise(clean_u, pct, rng)
            data = {"x": xx.ravel(), "t": tt.ravel(), "u": noisy_u.ravel()}
            base = dict(system="heat", noise_pct=pct, noise_seed=ns)

            def score(pred):
                m = heat_metrics(pred, ref)
                return {"mse": m["mse"], "rel_l2": m["rel_l2"]}

            model, res = train_heat(p, activation="tanh", adam_epochs=cfg["adam"], lbfgs_iters=cfg["lbfgs"],
                                    data=data, seed=ns, device=device, log_every=cfg["log_every"], **arch)
            rows.append(dict(base, method="PINN (physics + data)", **score(model.predict_grid(x, t)),
                             time_s=res["train_time_s"]))
            if ns == 0:
                store[f"pinn_{pct}"] = model.predict_grid(x, t)

            # Data-only network; it also receives the known initial and boundary conditions as ordinary samples.
            model, res = train_heat(p, activation="tanh", adam_epochs=cfg["adam"], lbfgs_iters=cfg["lbfgs"],
                                    use_physics=False, data=data, seed=ns, device=device,
                                    log_every=cfg["log_every"], **arch)
            rows.append(dict(base, method="NN regression (data only)", **score(model.predict_grid(x, t)),
                             time_s=res["train_time_s"]))
            if ns == 0:
                store[f"nn_{pct}"] = model.predict_grid(x, t)

            # Bicubic interpolation on the tensor grid of sensors, extended with the exact boundary/initial values.
            t0 = time.perf_counter()
            gx = np.concatenate([[0.0], sensors_x, [1.0]])
            gt = np.concatenate([[0.0], times])
            values = np.zeros((len(gt), len(gx)))
            values[0] = p.initial(gx)
            values[1:, 1:-1] = noisy_u
            spline = RectBivariateSpline(gx, gt, values.T, kx=3, ky=3)
            interp = spline(x, t).T
            rows.append(dict(base, method="Bicubic interpolation", **score(interp), time_s=time.perf_counter() - t0))
            if ns == 0:
                store[f"interp_{pct}"] = interp
                store[f"obs_{pct}"] = np.column_stack([xx.ravel(), tt.ravel(), noisy_u.ravel()])
    store["x"], store["t"], store["ref"] = x, t, ref
    return rows


def heat_hyper(cfg: dict, device: str | None, histories: dict) -> list[dict]:
    p = HeatParams()
    x, t = heat_grid(p)
    ref = exact(p, x, t)
    h = cfg["hyper"]
    width = DEFAULT_ARCH["heat"]["width"]
    rows = []
    for layers, act, ncol in itertools.product(h["layers"], h["acts"], h["colloc"]):
        for seed in range(h["seeds"]):
            model, res = train_heat(p, hidden_layers=layers, width=width, activation=act, n_colloc=ncol,
                                    adam_epochs=cfg["adam"], lbfgs_iters=cfg["lbfgs"], seed=seed, device=device,
                                    eval_x=x[::4], eval_t=t[::4], log_every=cfg["log_every"])
            m = heat_metrics(model.predict_grid(x, t), ref)
            rows.append(dict(system="heat", layers=layers, activation=act, n_colloc=ncol, seed=seed, **m,
                             time_s=res["train_time_s"], final_loss=res["final_loss"],
                             failed=bool(not np.isfinite(m["rel_l2"]) or m["rel_l2"] > FAILURE_THRESHOLD)))
            histories[_hist_key("heat_hyper", layers=layers, act=act, ncol=ncol, seed=seed)] = res["history"]
    return rows
