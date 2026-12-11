#!/usr/bin/env python3
"""Turn result CSVs into LaTeX tables (booktabs) and a Markdown summary.

    python tools/make_tables.py --results results/full --out paper/tables
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def sci(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "--"
    return f"{v:.2e}"


def tex_table(caption: str, label: str, header: list[str], rows: list[list[str]], align: str) -> str:
    lines = [r"\begin{table}[t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering\small",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def clean_tables(res: Path, out: Path, md: list[str]) -> None:
    for system, metric in (("projectile", "rel_l2_pos"), ("heat", "rel_l2")):
        path = res / f"{system}_clean.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        agg = []
        for (method, setting), g in df.groupby(["method", "setting"], sort=False):
            if method == "PINN":
                continue
            agg.append([method, setting, sci(g["mse_pos" if system == "projectile" else "mse"].iloc[0]),
                        sci(g[metric].iloc[0]), sci(g["time_s"].iloc[0]), "--"])
        pinn = df[df["method"] == "PINN"]
        if len(pinn):
            col_mse = "mse_pos" if system == "projectile" else "mse"
            agg.append(["PINN (mean $\\pm$ SD over seeds)", f"{len(pinn)} seeds",
                        f"{sci(pinn[col_mse].mean())}", f"{sci(pinn[metric].mean())} $\\pm$ {sci(pinn[metric].std(ddof=1))}",
                        f"{pinn['time_s'].mean():.1f} (train)", sci(pinn["inference_s"].mean())])
        unit = "m$^2$" if system == "projectile" else "dimensionless"
        (out / f"clean_{system}.tex").write_text(tex_table(
            f"{system.capitalize()}: clean-data accuracy and cost. MSE in {unit}; time in seconds.",
            f"tab:clean_{system}", ["Method", "Setting", "MSE", "Rel. $L_2$", "Time (s)", "Inference (s)"], agg, "llrrrr"))
        md.append(f"### {system.capitalize()} clean\n\n" + df.round(6).to_markdown(index=False) + "\n")


def noisy_tables(res: Path, out: Path, md: list[str]) -> None:
    for system, metric in (("projectile", "rel_l2_pos"), ("heat", "rel_l2")):
        path = res / f"{system}_noisy.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        rows = []
        for (pct, method), g in df.groupby(["noise_pct", "method"], sort=False):
            rows.append([rf"{int(pct)}\%", method, f"{g[metric].mean():.4f} $\\pm$ {g[metric].std(ddof=1):.4f}", str(len(g))])
        (out / f"noisy_{system}.tex").write_text(tex_table(
            f"{system.capitalize()}: relative $L_2$ error under sensor noise (mean $\\pm$ SD over noise realisations).",
            f"tab:noisy_{system}", ["Noise", "Method", "Rel. $L_2$ error", "Runs"], rows, "llrr"))
        md.append(f"### {system.capitalize()} noisy\n\n" + df.groupby(["noise_pct", "method"])[metric]
                  .agg(["mean", "std", "count"]).round(5).to_markdown() + "\n")


def hyper_tables(res: Path, out: Path, md: list[str]) -> None:
    for system, metric in (("projectile", "rel_l2_pos"), ("heat", "rel_l2")):
        path = res / f"{system}_hyper.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        g = df.groupby(["activation", "layers", "n_colloc"]).agg(
            median=(metric, "median"), worst=(metric, "max"), fails=("failed", "sum"), runs=("seed", "count"),
            train=("time_s", "mean")).reset_index()
        rows = [[r.activation, str(r.layers), str(r.n_colloc), sci(r.median), sci(r.worst),
                 f"{int(r.fails)}/{int(r.runs)}", f"{r.train:.1f}"] for r in g.itertuples()]
        (out / f"hyper_{system}.tex").write_text(tex_table(
            f"{system.capitalize()}: PINN hyper-parameter study. A run fails when its relative $L_2$ error exceeds 5\\%.",
            f"tab:hyper_{system}",
            ["Activation", "Layers", "Colloc.", "Median err.", "Worst err.", "Failed", "Train (s)"], rows, "lrrrrrr"))
        md.append(f"### {system.capitalize()} hyper-parameters\n\n" + g.round(6).to_markdown(index=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/full")
    ap.add_argument("--out", default="paper/tables")
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md: list[str] = [f"# Results summary ({res})\n"]
    clean_tables(res, out, md)
    noisy_tables(res, out, md)
    hyper_tables(res, out, md)
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("tables written to", out)


if __name__ == "__main__":
    main()
