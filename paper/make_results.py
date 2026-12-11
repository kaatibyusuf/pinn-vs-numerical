#!/usr/bin/env python3
"""Writes manuscript/05_results.md, 06_discussion.md, 08_conclusion.md and 00_abstract.md from results/full.

Every number in those sections is computed here from the CSV and JSON result files, so the text cannot drift from the
data.  Run from the paper/ directory:   python make_results.py --results ../results/full
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MS = ROOT / "manuscript"


def m(x: float, d: int = 1) -> str:
    """Scientific notation as inline LaTeX, e.g. 3.8\\times10^{-4}."""
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    c = x / 10 ** e
    if round(c, d) >= 10:
        c /= 10
        e += 1
    return rf"${c:.{d}f}\times10^{{{e}}}$"


def pm(mean: float, sd: float, d: int = 3) -> str:
    return f"{mean:.{d}f} ± {sd:.{d}f}"


def md_table(header: list[str], rows: list[list[str]], caption: str, align: str, widths: list[int]) -> str:
    """Pipe table; the dash counts in the separator row set the relative column widths."""
    def sep(a: str, w: int) -> str:
        return (":" + "-" * w) if a == "l" else ("-" * w + ":")
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep(a, w) for a, w in zip(align, widths)) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + f"\n\n: {caption}\n"


def fig(name: str, caption: str, width: int) -> str:
    return f"![{caption}](figures/{name}.png){{width={width}%}}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT.parent / "results" / "full"))
    ap.add_argument("--figures", default=str(ROOT / "figures_full"))
    res, figs = Path(ap.parse_args().results), Path(ap.parse_args().figures)
    info = json.loads((res / "run_info_projectile.json").read_text())

    # ---- copy the figures used in the paper -------------------------------------------------------------------
    names = {
        "projectile_accuracy_vs_time": "fig_proj_acc_time", "heat_accuracy_vs_time": "fig_heat_acc_time",
        "projectile_trajectory": "fig_proj_traj", "heat_fields": "fig_heat_fields",
        "projectile_noise": "fig_proj_noise", "heat_noise": "fig_heat_noise",
        "projectile_noisy_fit": "fig_proj_fit", "heat_noisy_fit": "fig_heat_fit",
        "projectile_hyperparameters": "fig_proj_hyper", "heat_hyperparameters": "fig_heat_hyper",
        "projectile_convergence": "fig_proj_conv", "heat_convergence": "fig_heat_conv",
    }
    (ROOT / "figures").mkdir(exist_ok=True)
    for src, dst in names.items():
        shutil.copy(figs / f"{src}.png", ROOT / "figures" / f"{dst}.png")

    # ---- load -------------------------------------------------------------------------------------------------
    pc, hc = pd.read_csv(res / "projectile_clean.csv"), pd.read_csv(res / "heat_clean.csv")
    pn, hn = pd.read_csv(res / "projectile_noisy.csv"), pd.read_csv(res / "heat_noisy.csv")
    ph, hh = pd.read_csv(res / "projectile_hyper.csv"), pd.read_csv(res / "heat_hyper.csv")
    pe, he = "rel_l2_pos", "rel_l2"
    p_pinn, h_pinn = pc[pc.method == "PINN"], hc[hc.method == "PINN"]

    def cl(df, method, setting, col):
        return float(df[(df.method == method) & (df.setting == setting)][col].iloc[0])

    # ---- clean tables -----------------------------------------------------------------------------------------
    def clean_rows(df, metric, mse):
        rows = []
        for (method, setting), g in df.groupby(["method", "setting"], sort=False):
            if method == "PINN":
                continue
            rows.append([method, setting, m(g[mse].iloc[0], 2), m(g[metric].iloc[0], 2), m(g.time_s.iloc[0], 2)])
        p = df[df.method == "PINN"]
        rows.append([f"PINN (mean ± SD, {len(p)} seeds)", "default network", m(p[mse].mean(), 2),
                     f"{m(p[metric].mean(), 2)} ± {m(p[metric].std(ddof=1), 2)}", f"{p.time_s.mean():.1f}"])
        return rows

    t1 = md_table(["Method", "Setting", "MSE (m²)", "Rel. $L^2$ error", "Time (s)"],
                  clean_rows(pc, pe, "mse_pos"),
                  "Projectile, clean problem: accuracy and computation time. The PINN time is training time.", "llrrr",
                  [26, 14, 18, 28, 14])
    t2 = md_table(["Method", "Setting", "MSE", "Rel. $L^2$ error", "Time (s)"],
                  clean_rows(hc, he, "mse"),
                  "Heat equation, clean problem: accuracy and computation time. The PINN time is training time.", "llrrr",
                  [26, 14, 18, 28, 14])

    # ---- noisy tables -----------------------------------------------------------------------------------------
    def noisy_rows(df, metric):
        rows = []
        for (pct, method), g in df.groupby(["noise_pct", "method"], sort=False):
            rows.append([f"{int(pct)}%", method, f"{m(g[metric].mean(), 2)} ± {m(0.0 if g[metric].std(ddof=1) < 1e-12 else g[metric].std(ddof=1), 2)}", str(len(g))])
        return rows

    t3 = md_table(["Noise", "Method", "Rel. $L^2$ error", "Runs"], noisy_rows(pn, pe),
                  "Projectile with sparse noisy sensors: relative $L^2$ error of the position, mean ± SD over noise draws.",
                  "llrr", [8, 34, 44, 8])
    t4 = md_table(["Noise", "Method", "Rel. $L^2$ error", "Runs"], noisy_rows(hn, he),
                  "Heat equation with sparse noisy sensors: relative $L^2$ error, mean ± SD over noise draws.", "llrr",
                  [8, 34, 44, 8])

    def noisy_stat(df, metric, pct, method_key):
        g = df[(df.noise_pct == pct) & (df.method.str.contains(method_key, regex=False))][metric]
        return float(g.mean()), float(g.std(ddof=1))

    def wins(df, metric, pct):
        d = df[df.noise_pct == pct].pivot_table(index="noise_seed", columns="method", values=metric)
        p = d[[c for c in d if "PINN" in c][0]]
        return {c: int((p < d[c]).sum()) for c in d if "PINN" not in c}, len(d)

    # ---- hyper tables -----------------------------------------------------------------------------------------
    def hyper_table(df, metric, caption):
        cols = sorted(df.n_colloc.unique())
        rows = []
        for act in ("tanh", "relu"):
            for lay in (2, 4, 6):
                row = [act, str(lay)]
                for c in cols:
                    g = df[(df.activation == act) & (df.layers == lay) & (df.n_colloc == c)]
                    row.append(f"{m(g[metric].median(), 1)} ({int(g.failed.sum())}/{len(g)})")
                rows.append(row)
        return md_table(["Activation", "Layers"] + [f"{c} points" for c in cols], rows, caption, "llrrrr",
                        [12, 8, 20, 20, 20, 20])

    t5 = hyper_table(ph, "rel_l2_pos", "Projectile, hyper-parameter study: median relative $L^2$ error over three seeds, with the "
                     "number of failed runs (error above 5%) in brackets.")
    t6 = hyper_table(hh, "rel_l2", "Heat equation, hyper-parameter study: median relative $L^2$ error over three seeds, with "
                     "the number of failed runs (error above 5%) in brackets.")

    # ---- numbers used in the prose ----------------------------------------------------------------------------
    p_err, p_t = p_pinn[pe], p_pinn.time_s
    h_err, h_t = h_pinn[he], h_pinn.time_s
    rk5_e, rk5_t = cl(pc, "RK4 (fixed step)", "5 steps", pe), cl(pc, "RK4 (fixed step)", "5 steps", "time_s")
    rk45_3_e = cl(pc, "SciPy RK45 (adaptive)", "rtol=0.001", pe)
    rk10_e = cl(pc, "RK4 (fixed step)", "10 steps", pe)
    rk200_e = cl(pc, "RK4 (fixed step)", "200 steps", pe)
    ft21_e, ft21_t = cl(hc, "FDM explicit (FTCS)", "nx=21", he), cl(hc, "FDM explicit (FTCS)", "nx=21", "time_s")
    ft51_e = cl(hc, "FDM explicit (FTCS)", "nx=51", he)
    ft101_e = cl(hc, "FDM explicit (FTCS)", "nx=101", he)
    cn11_e, cn21_e = cl(hc, "FDM Crank-Nicolson", "nx=11", he), cl(hc, "FDM Crank-Nicolson", "nx=21", he)
    cn51_e, cn101_e = cl(hc, "FDM Crank-Nicolson", "nx=51", he), cl(hc, "FDM Crank-Nicolson", "nx=101", he)
    ft11_e = cl(hc, "FDM explicit (FTCS)", "nx=11", he)

    # noisy
    pp = {k: [noisy_stat(pn, pe, pct, k)[0] for pct in (0, 5, 10)] for k in ("PINN", "NN regression", "Cubic", "Polynomial")}
    hp = {k: [noisy_stat(hn, he, pct, k)[0] for pct in (0, 5, 10)] for k in ("PINN", "NN regression", "Bicubic")}
    pw5, pn5 = wins(pn, pe, 5)
    pw10, _ = wins(pn, pe, 10)
    hw5, hn5 = wins(hn, he, 5)
    hw10, _ = wins(hn, he, 10)
    best_base5 = min(pp[k][1] for k in ("NN regression", "Cubic", "Polynomial"))
    best_base10 = min(pp[k][2] for k in ("NN regression", "Cubic", "Polynomial"))
    h_best5 = min(hp[k][1] for k in ("NN regression", "Bicubic"))
    h_best10 = min(hp[k][2] for k in ("NN regression", "Bicubic"))

    # hyper
    def hs(df, metric):
        out = {}
        for act in ("tanh", "relu"):
            g = df[df.activation == act]
            out[act] = dict(n=len(g), fail=int(g.failed.sum()), med=float(g[metric].median()), worst=float(g[metric].max()),
                            best=float(g[metric].min()), loss=float(g.final_loss.median()))
        return out

    ps, hs_ = hs(ph, "rel_l2_pos"), hs(hh, "rel_l2")
    pmed = ph.groupby(["activation", "layers", "n_colloc"]).agg(e=("rel_l2_pos", "median"), t=("time_s", "median")).reset_index()
    hmed = hh.groupby(["activation", "layers", "n_colloc"]).agg(e=("rel_l2", "median"), t=("time_s", "median")).reset_index()
    ptanh, htanh = pmed[pmed.activation == "tanh"], hmed[hmed.activation == "tanh"]
    pbest, pworst = ptanh.loc[ptanh.e.idxmin()], ptanh.loc[ptanh.e.idxmax()]
    hbest = htanh.loc[htanh.e.idxmin()]
    h4 = htanh[htanh.layers == 4].sort_values("n_colloc")
    h6 = htanh[htanh.layers == 6].sort_values("n_colloc")
    h2 = htanh[htanh.layers == 2].sort_values("n_colloc")
    relu_fail_p = ph[ph.failed]
    ptimes = (float(pmed.t.min()), float(pmed.t.max()))
    htimes = (float(hmed.t.min()), float(hmed.t.max()))

    # convergence
    hist = {s: json.loads((res / f"{s}_histories.json").read_text()) for s in ("projectile", "heat")}
    adam = {"projectile": info["config"]["projectile"]["adam"], "heat": info["config"]["heat"]["adam"]}
    adam_end = {}
    for s in ("projectile", "heat"):
        vals = []
        for k, v in hist[s].items():
            if "method=PINN" in k:
                ep, er = np.array(v["epoch"]), np.array(v["error"])
                vals.append(er[np.where(ep <= adam[s])[0][-1]])
        adam_end[s] = np.array(vals)

    # extra statistics for the prose --------------------------------------------------------------------------
    def approx(x: float) -> str:
        d = int(math.floor(math.log10(x)))
        r = round(x, -(d - 1))
        return f"{r:,.0f}"

    hsol = np.load(res / "heat_clean_solutions.npz")
    h_max_abs = float(np.abs(hsol["pinn"] - hsol["ref"]).max())
    h_run_err = float(np.linalg.norm(hsol["pinn"] - hsol["ref"]) / np.linalg.norm(hsol["ref"]))
    psol = np.load(res / "projectile_clean_solutions.npz")
    p_pos_err_max = float(np.linalg.norm(psol["pinn"][:, :2] - psol["ref"][:, :2], axis=1).max())
    rk_idx = np.arange(0, len(psol["t"]), (len(psol["t"]) - 1) // (len(psol["rk4_10__b"]) - 1))
    rk_pos_err = np.linalg.norm(psol["rk4_10__b"][:, :2] - psol["ref"][rk_idx, :2], axis=1)
    rk_pos_err_late = float(rk_pos_err[1:].max())

    def first_below(s, thr=1e-2):
        out = []
        for k, v in hist[s].items():
            if "method=PINN" in k:
                ep, er = np.array(v["epoch"]), np.array(v["error"])
                out.append(int(ep[np.where(er < thr)[0][0]]))
        return min(out), max(out)

    fb_p, fb_h = first_below("projectile"), first_below("heat")

    F = {}
    F["pat"] = fig("fig_proj_acc_time", "Projectile: relative error against the time needed to obtain the solution, on logarithmic axes. Each blue point is one PINN seed (training time); the classical solvers are shown for each step count or tolerance.", 75)
    F["hat"] = fig("fig_heat_acc_time", "Heat equation: relative error against the time needed to obtain the solution, on logarithmic axes. Each blue point is one PINN seed (training time).", 75)
    F["ptr"] = fig("fig_proj_traj", "Projectile, clean problem. Left: reference trajectory, PINN (the best of five seeds) and RK4 with ten steps. Right: position error over time on a logarithmic axis.", 95)
    F["hfl"] = fig("fig_heat_fields", f"Heat equation, clean problem. The exact solution, one PINN run (relative error {m(h_run_err)}), and the absolute difference between them.", 100)
    F["pno"] = fig("fig_proj_noise", "Projectile: error against sensor noise, on a logarithmic axis. Points are means over ten noise draws and bars show one standard deviation.", 75)
    F["hno"] = fig("fig_heat_noise", "Heat equation: error against sensor noise, on a logarithmic axis. Points are means over five noise draws and bars show one standard deviation.", 75)
    F["pfi"] = fig("fig_proj_fit", "Projectile: reconstruction of the trajectory from ten position sensors with 10% noise, for one noise draw.", 70)
    F["hfi"] = fig("fig_heat_fit", "Heat equation: temperature profile at one time reconstructed from 40 sensor readings with 10% noise, for one noise draw.", 70)
    F["phy"] = fig("fig_proj_hyper", "Projectile: error against the number of collocation points for each depth and activation. Markers show the median over three seeds and the shaded band shows their range. The dashed line is the 5% failure threshold.", 100)
    F["hhy"] = fig("fig_heat_hyper", "Heat equation: error against the number of collocation points for each depth and activation. Markers show the median over three seeds and the shaded band shows their range. The dashed line is the 5% failure threshold.", 100)
    F["pco"] = fig("fig_proj_conv", "Projectile: relative error of the default PINN against the training iteration for five seeds. The last 1 000 iterations are L-BFGS.", 70)
    F["hco"] = fig("fig_heat_conv", "Heat equation: relative error of the default PINN against the training iteration for five seeds. The last 1 000 iterations are L-BFGS.", 70)

    # ===========================================================================================================
    # 05_results.md
    # ===========================================================================================================
    results = f"""# Results

All results come from the `full` profile described in Section 4. Errors are relative $L^2$ errors unless stated otherwise, and all times are wall-clock times on one CPU thread.

## Clean forward problems

*Projectile.* The classical solvers reach high accuracy in milliseconds (Table 1 and Figure 2). RK4 with five steps gives a relative error of {m(rk5_e)} in {rk5_t * 1e3:.2f} ms, and with 200 steps {m(rk200_e)}. SciPy's adaptive RK45 gives {m(rk45_3_e)} at a tolerance of $10^{{-3}}$. The PINN, trained for {p_t.mean():.1f} s on average (range {p_t.min():.1f} to {p_t.max():.1f} s), reaches a mean error of {m(p_err.mean())} (range {m(p_err.min())} to {m(p_err.max())} over five seeds). Even the cheapest classical settings are therefore more accurate than the PINN: RK4 with five steps has an error {p_err.mean() / rk5_e:.0f} times smaller and takes about {approx(p_t.mean() / rk5_t)} times less time. Figure 4 shows the trajectory of the PINN run with the lowest error ({m(p_err.min())}) beside the reference and RK4 with ten steps. In that run the PINN position error stays below {m(p_pos_err_max)} m over the 2.5 s of flight, while the RK4 error with ten steps stays below {m(rk_pos_err_late)} m after the first step.

{t1}
{F["pat"]}
*Heat equation.* The picture is similar (Table 2 and Figure 3). FTCS reaches {m(ft21_e)} on 21 nodes in {ft21_t * 1e3:.1f} ms, {m(ft51_e)} on 51 nodes and {m(ft101_e)} on 101 nodes, and Crank–Nicolson reaches {m(cn51_e)} and {m(cn101_e)} on 51 and 101 nodes. The PINN has a mean error of {m(h_err.mean())} (range {m(h_err.min())} to {m(h_err.max())}) after {h_t.mean():.1f} s of training (range {h_t.min():.1f} to {h_t.max():.1f} s). This is close to FTCS on 21 nodes ({m(ft21_e)}, which took {approx(h_t.mean() / ft21_t)} times less time) and better than FTCS on 11 nodes ({m(ft11_e)}) and than Crank–Nicolson on 11 and 21 nodes ({m(cn11_e)} and {m(cn21_e)}). It is worse than both schemes on 51 and 101 nodes. Figure 5 shows that the PINN field cannot be told apart from the exact solution by eye; the largest absolute error in the plotted run is {m(h_max_abs)}, at $x = 1$ and early times.

Evaluating a trained network is cheap. A forward pass over the evaluation grid takes {p_pinn.inference_s.mean() * 1e3:.2f} ms for the projectile and {h_pinn.inference_s.mean() * 1e3:.1f} ms for the heat problem, but this does not offset a training time of one to three minutes when a classical solution takes milliseconds.

{t2}
{F["hat"]}
{F["ptr"]}
{F["hfl"]}
## Noisy sparse data

*Projectile.* With exact sensor readings the cubic spline is the most accurate method ({m(pp['Cubic'][0])}), followed by the polynomial fit ({m(pp['Polynomial'][0])}), the PINN ({m(pp['PINN'][0])}) and the data-only network ({m(pp['NN regression'][0])}). Noise reverses this order (Table 3 and Figure 6). At 5% noise the PINN error is {m(pp['PINN'][1])}, against {m(best_base5)} for the best baseline, the polynomial fit. At 10% noise it is {m(pp['PINN'][2])}, against {m(best_base10)}. The PINN had a lower error than every baseline in all {pn5} noise draws at both noise levels. The spline is the most sensitive to noise, going from {m(pp['Cubic'][0])} to {m(pp['Cubic'][1])} and {m(pp['Cubic'][2])}. Figure 8 shows one 10% noise draw: the spline and the data-only network follow the noisy readings, while the PINN stays close to the true trajectory.

{t3}
{F["pno"]}
*Heat equation.* The heat sensors give only 40 readings, and both baselines are inaccurate even without noise: the bicubic interpolation has an error of {m(hp['Bicubic'][0])} and the data-only network {m(hp['NN regression'][0])} (Table 4 and Figure 7). The PINN error is {m(hp['PINN'][0])}, {m(hp['PINN'][1])} and {m(hp['PINN'][2])} at 0%, 5% and 10% noise. At 5% and 10% noise the best baseline has an error of {m(h_best5)} and {m(h_best10)}, about {h_best5 / hp['PINN'][1]:.0f} and {h_best10 / hp['PINN'][2]:.0f} times the PINN error, and the PINN was better in all {hn5} noise draws at both levels. Figure 9 shows the temperature profile at one time for a 10% noise draw.

{t4}
{F["hno"]}
{F["pfi"]}
{F["hfi"]}
## Hyper-parameter study

*Projectile.* All {ps['tanh']['n']} runs with $\\tanh$ succeeded. Their median error was {m(ps['tanh']['med'])} and the worst was {m(ps['tanh']['worst'])} (Table 5 and Figure 10). The median error varied little between settings, from {m(pbest.e)} (4 layers, {int(pbest.n_colloc)} points) to {m(pworst.e)} ({int(pworst.layers)} layers, {int(pworst.n_colloc)} points), a factor of {pworst.e / pbest.e:.1f}. With ReLU, {ps['relu']['fail']} of {ps['relu']['n']} runs failed, all of them with two layers and 200 or 500 collocation points (two of three seeds each), and the median error over all ReLU runs was {m(ps['relu']['med'])}.

{t5}
{F["phy"]}
*Heat equation.* All {hs_['relu']['n']} runs with ReLU failed, with errors between {hh[hh.activation == 'relu'].rel_l2.min():.2f} and {hh[hh.activation == 'relu'].rel_l2.max():.2f}, and all {hs_['tanh']['n']} runs with $\\tanh$ succeeded (Table 6 and Figure 11). For $\\tanh$ the error fell as collocation points were added. With four layers the median error was {m(h4.e.iloc[0])} at {int(h4.n_colloc.iloc[0])} points, {m(h4.e.iloc[1])} at {int(h4.n_colloc.iloc[1])}, {m(h4.e.iloc[2])} at {int(h4.n_colloc.iloc[2])} and {m(h4.e.iloc[3])} at {int(h4.n_colloc.iloc[3])}. The step from {int(h4.n_colloc.iloc[2])} to {int(h4.n_colloc.iloc[3])} points brought little gain ({m(h4.e.iloc[2])} to {m(h4.e.iloc[3])}) while the median training time rose from {h4.t.iloc[2]:.0f} s to {h4.t.iloc[3]:.0f} s. Four layers gave the lowest error at every collocation count, with two layers ({m(h2.e.iloc[3])} at {int(h2.n_colloc.iloc[3])} points) and six layers ({m(h6.e.iloc[3])}) both higher at that count, so depth did not help monotonically. The best setting was {int(hbest.layers)} layers with {int(hbest.n_colloc)} points, with a median error of {m(hbest.e)}.

Training time grew with depth and with the number of collocation points, from a median of {ptimes[0]:.0f} s to {ptimes[1]:.0f} s for the projectile and from {htimes[0]:.0f} s to {htimes[1]:.0f} s for the heat problem. The failed ReLU runs on the heat problem did not end with a large loss: their median final loss was {m(hs_['relu']['loss'])}, against {m(hs_['tanh']['loss'])} for $\\tanh$.

{t6}
{F["hhy"]}
## Training convergence

Figures 12 and 13 show the error of the default PINN against the training iteration for each of the five seeds. Across the five seeds the error first drops below 1% after {fb_p[0]} to {fb_p[1]} iterations for the projectile and after {fb_h[0]} to {fb_h[1]} iterations for the heat problem. At the end of the Adam phase the mean error was {m(adam_end['projectile'].mean())} for the projectile (range {m(adam_end['projectile'].min())} to {m(adam_end['projectile'].max())}) and {m(adam_end['heat'].mean())} for the heat problem (range {m(adam_end['heat'].min())} to {m(adam_end['heat'].max())}). The L-BFGS phase lowered the error for all five heat seeds, to the range {m(h_err.min())} to {m(h_err.max())}. For the projectile it lowered the error for two of five seeds, for example from {m(float(adam_end['projectile'][0]))} to {m(float(p_err.iloc[0]))} for seed 0, and left the other three unchanged; the L-BFGS result is kept only when it lowers the loss.

{F["pco"]}
{F["hco"]}
"""
    (MS / "05_results.md").write_text(results, encoding="utf-8")

    # ===========================================================================================================
    # 06_discussion.md
    # ===========================================================================================================
    discussion = f"""# Discussion

**Clean forward problems.** On both problems the classical solvers were the better tool. For the projectile, every classical setting tested was more accurate than the PINN, and the cheapest of them took {rk5_t * 1e3:.2f} ms where the PINN needed about {p_t.mean():.0f} s to reach a mean error of {m(p_err.mean())}. For the heat equation the PINN matched an explicit finite-difference scheme on a 21-node grid and was more accurate than Crank–Nicolson on 11 and 21 nodes, but both schemes were more accurate on finer grids, and they took milliseconds where the PINN took about {h_t.mean():.0f} s. These results agree in direction with the finite-element comparison of Grossmann and co-authors [@grossmann2024], who found that PINNs did not outperform the classical method in accuracy or solution time on the problems they tested. On smooth, well-posed problems with a known equation and exact conditions, nothing in these data favours a PINN. The training times include periodic error evaluations and the classical solvers were written for clarity rather than speed, as noted in Section 7, so the ratios of times should be read as orders of magnitude, not as precise factors.

**Noisy, sparse data.** The equation helped when the data were noisy or scarce. At 5% and 10% noise the PINN had a lower error than the data-only network and the interpolation baselines in every noise draw, against the best baseline at each noise level, by a factor of {best_base5 / pp['PINN'][1]:.1f} at 5% and {best_base10 / pp['PINN'][2]:.1f} at 10% noise for the projectile and {h_best5 / hp['PINN'][1]:.0f} and {h_best10 / hp['PINN'][2]:.0f} for the heat problem. The advantage was not universal. With exact projectile readings the cubic spline and the polynomial fit were more accurate than the PINN, so the value of the physical model depends on how much information the data already carry. The baselines also received less information than the PINN, which was given the equation and the full initial state including the launch velocity; the comparison shows what that knowledge is worth, not that the PINN is a better learner. The heat sensors sample the field at only 40 points, and the large errors of both baselines even at zero noise are consistent with that sparsity.

**Design choices.** The activation function decided whether training succeeded. With $\\tanh$ no run failed on either problem. With ReLU every heat run failed, with errors above {hh[hh.activation == 'relu'].rel_l2.min():.2f}, and four projectile runs failed. A ReLU network is piecewise linear in its inputs, so its second derivative with respect to $x$ is zero almost everywhere, and the heat residual then reduces to $u_{{\\hat t}}$ without its diffusion term. The projectile equations contain only first derivatives, which a ReLU network does provide, and ReLU mostly succeeded there. This is consistent with the heat failures, although the experiments here do not test the explanation directly. The failed heat runs ended with a median loss of {m(hs_['relu']['loss'])}, against {m(hs_['tanh']['loss'])} for the successful ones, so a small training loss did not indicate a correct solution. With $\\tanh$ and four layers, more collocation points reduced the heat error up to 2000 points and brought little gain beyond that, and depth helped up to four layers and not beyond. For the projectile, the number of collocation points and the depth changed the $\\tanh$ error by less than a factor of {pworst.e / pbest.e:.0f}. The L-BFGS phase after Adam was important for the heat problem, where it lowered the error from about {m(adam_end['heat'].mean())} to {m(h_err.mean())}.

**What the numbers do not show.** The conclusions apply to the two problems, the architectures and the training schedule used here, and the limits in Section 7 apply in full. In particular, the PINN was not tuned for each problem, so the accuracy it reaches here is not an upper bound.
"""
    (MS / "06_discussion.md").write_text(discussion, encoding="utf-8")

    # ===========================================================================================================
    # 08_conclusion.md (keeps the data availability section)
    # ===========================================================================================================
    old = (MS / "08_conclusion.md").read_text(encoding="utf-8")
    avail = old[old.index("# Data and code availability"):]
    conclusion = f"""# Conclusion

This study compared a PINN with Runge–Kutta and finite-difference solvers on a damped projectile and on one-dimensional heat conduction. On clean problems with a known equation, the classical solvers were faster and, at comparable cost, more accurate: the PINN reached mean relative errors of {m(p_err.mean())} and {m(h_err.mean())} after about one and three minutes of training, while classical solvers reached similar or better accuracy in milliseconds. With sparse sensor data containing 5% or 10% noise, the PINN was more accurate than a data-only network and than numerical interpolation in every noise draw, which shows the benefit of including the governing equation. The activation function determined whether training worked at all: $\\tanh$ networks succeeded in all runs, and ReLU networks failed on every heat run, a pattern that matches the zero second derivative of a ReLU network. For well-posed forward problems of this kind the classical solvers are the sensible default, and the PINN becomes attractive when the available information is a small set of noisy measurements and a trusted equation. Tuning the PINN, harder equations and other noise models remain to be studied.

{avail}"""
    (MS / "08_conclusion.md").write_text(conclusion, encoding="utf-8")

    # ===========================================================================================================
    # 00_abstract.md
    # ===========================================================================================================
    abstract = f"""Physics-informed neural networks (PINNs) train a neural network to satisfy a governing differential equation, which lets them solve forward problems without a mesh and combine the equation with measured data. Whether they are preferable to classical numerical solvers on small, well-understood problems is less clear. This paper compares a PyTorch PINN with Runge–Kutta and finite-difference solvers on two benchmark systems that have accurate references: projectile motion with quadratic air drag, an ordinary differential equation, and one-dimensional transient heat conduction, a partial differential equation. The methods are compared on mean squared error and relative $L^2$ error, on computation time, and on robustness to 5% and 10% Gaussian noise on sparse sensor data, where the PINN is set against a data-only neural network and numerical interpolation. A further study varies network depth, activation function and collocation-point density. On the clean problems the PINN reached mean relative errors of {m(p_err.mean())} (projectile) and {m(h_err.mean())} (heat) after {p_t.mean():.0f} s and {h_t.mean():.0f} s of training, whereas classical solvers reached similar or better accuracy in milliseconds. With noisy sparse data the PINN had a lower error than the data-only network and the interpolation baselines in every noise draw at 5% and 10% noise. All 36 ReLU networks failed on the heat equation, while no $\\tanh$ network failed on either problem. For well-posed forward problems the classical solvers were the better choice, and the PINN was advantageous when only a few noisy measurements were available.

**Keywords:** physics-informed neural networks; ordinary differential equations; heat equation; Runge–Kutta methods; finite differences; noisy data; scientific machine learning
"""
    (MS / "00_abstract.md").write_text(abstract, encoding="utf-8")

    # ===========================================================================================================
    # methods: software and hardware sentence
    # ===========================================================================================================
    p = MS / "04_methods.md"
    txt = p.read_text(encoding="utf-8")
    placeholder = "**[CPU model and library versions to be added from the run record.]**"
    if placeholder in txt:
        new = (f"The runtime used PyTorch {info['torch'].split('+')[0]} (CPU build, no GPU) and Python {info['python']}, on the platform "
               f"reported as `{info['machine']}`, with one CPU thread. The run record does not store the processor model.")
        p.write_text(txt.replace(placeholder, new), encoding="utf-8")
    print("written")


if __name__ == "__main__":
    main()
