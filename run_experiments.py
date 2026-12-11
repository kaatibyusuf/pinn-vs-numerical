#!/usr/bin/env python3
"""Run the experiment suite and write CSV / JSON / NPZ files.

    python run_experiments.py --system all --profile quick     # about 20 CPU-minutes, pipeline check
    python run_experiments.py --system all --profile full      # manuscript configuration (use a GPU runtime)

Outputs go to results/<profile>/ (override with --out).
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pinnlab import experiments as ex


def save_rows(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  wrote {path} ({len(rows)} rows)", flush=True)


def run_system(name: str, profile: str, out: Path, device: str | None, stages: set[str]) -> None:
    cfg = ex.PROFILES[profile][name]
    hist_path = out / f"{name}_histories.json"
    histories = json.loads(hist_path.read_text()) if hist_path.exists() else {}  # keep stages run earlier
    t0 = time.time()
    print(f"[{name}] profile={profile} {cfg}", flush=True)
    clean_fn, noisy_fn, hyper_fn = {
        "projectile": (ex.projectile_clean, ex.projectile_noisy, ex.projectile_hyper),
        "heat": (ex.heat_clean, ex.heat_noisy, ex.heat_hyper),
    }[name]

    if "clean" in stages:
        store: dict = {}
        save_rows(clean_fn(cfg, device, store, histories), out / f"{name}_clean.csv")
        _save_store(out / f"{name}_clean_solutions.npz", store)
        print(f"[{name}] clean done in {time.time() - t0:.0f}s", flush=True)
    if "noisy" in stages:
        store = {}
        save_rows(noisy_fn(cfg, device, store, histories), out / f"{name}_noisy.csv")
        _save_store(out / f"{name}_noisy_solutions.npz", store)
        print(f"[{name}] noisy done in {time.time() - t0:.0f}s", flush=True)
    if "hyper" in stages:
        save_rows(hyper_fn(cfg, device, histories), out / f"{name}_hyper.csv")
        print(f"[{name}] hyper done in {time.time() - t0:.0f}s", flush=True)

    hist_path.write_text(json.dumps(histories))
    print(f"[{name}] finished in {time.time() - t0:.0f}s", flush=True)


def _save_store(path: Path, store: dict) -> None:
    flat = {}
    for key, value in store.items():
        if isinstance(value, tuple):  # (t, states) or (x, U) pairs
            flat[f"{key}__a"], flat[f"{key}__b"] = np.asarray(value[0]), np.asarray(value[1])
        else:
            flat[key] = np.asarray(value)
    np.savez(path, **flat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["projectile", "heat", "all"], default="all")
    ap.add_argument("--profile", choices=list(ex.PROFILES), default="quick")
    ap.add_argument("--stages", default="clean,noisy,hyper", help="comma separated subset of clean,noisy,hyper")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda when available)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = library default)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    out = Path(args.out or f"results/{args.profile}")
    out.mkdir(parents=True, exist_ok=True)
    systems = ["projectile", "heat"] if args.system == "all" else [args.system]
    info = dict(profile=args.profile, config=ex.PROFILES[args.profile], noise_levels=ex.NOISE_LEVELS,
                torch=torch.__version__, cuda=torch.cuda.is_available(), python=platform.python_version(),
                machine=platform.platform(), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / f"run_info_{'_'.join(systems)}.json").write_text(json.dumps(info, indent=2))
    for name in systems:
        run_system(name, args.profile, out, args.device, set(args.stages.split(",")))


if __name__ == "__main__":
    main()
