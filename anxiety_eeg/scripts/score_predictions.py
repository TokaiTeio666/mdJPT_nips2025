"""Recompute metrics from a saved predictions.csv (fast, resumable)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rd", ROOT / "scripts/run_downstream.py")
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--task", required=True, choices=["regression", "classification"])
    ap.add_argument("--ssh-name", default="ssl_align")
    ap.add_argument("--target", default="trait")
    args = ap.parse_args()

    run = ROOT / "results" / args.run_dir
    df = pd.read_csv(run / "predictions.csv")
    metrics = {}
    for v in df["variant"].unique():
        sub = df[df.variant == v].sort_values("subject")
        if not sub["subject"].is_unique:
            raise RuntimeError(f"duplicate subjects in {v}")
        metrics[v] = rd.evaluate(
            sub["y_true"].to_numpy(),
            sub["y_pred"].to_numpy(),
            args.task,
            folds=sub["fold"].to_numpy() if args.task == "classification" else None,
        )
        metrics[v]["n_scored"] = int(sub["subject"].nunique())
        print(f"[{v}] auc/rho={metrics[v].get('auc', metrics[v].get('spearman')):.3f} "
              f"p={metrics[v]['permutation']['p_value']:.4f}")
    out = {
        "config": "configs/base.yaml",
        "ssl_name": args.ssh_name,
        "seed": 0,
        "task": args.task,
        "target": args.target,
        "n_subjects": int(df["subject"].nunique()),
        "metrics": metrics,
    }
    (run / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", run / "metrics.json")


if __name__ == "__main__":
    main()
