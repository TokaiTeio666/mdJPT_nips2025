"""Build report tables with FDR correction and pairwise comparisons."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def load_run(name: str):
    p = RES / name / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def table_for(run: str, task: str, target: str, block: str) -> pd.DataFrame:
    m = load_run(run)
    if m is None:
        return pd.DataFrame()
    rows = []
    for v, met in m["metrics"].items():
        ci = met.get("spearman_ci") or met.get("auc_ci") or [np.nan, np.nan, np.nan]
        rows.append(
            {
                "variant": v,
                "n": m.get("n_subjects"),
                "spearman": met.get("spearman"),
                "pearson": met.get("pearson"),
                "mae": met.get("mae"),
                "auc": met.get("auc"),
                "balanced_accuracy": met.get("balanced_accuracy"),
                "ci_low": ci[1],
                "ci_high": ci[2],
                "p_perm": met.get("permutation", {}).get("p_value"),
            }
        )
    df = pd.DataFrame(rows)
    if len(df):
        df["q_bh"] = bh_fdr(df["p_perm"].fillna(1.0).to_numpy())
    return df


def main() -> None:
    specs = [
        ("state_full_eo", "regression", "state", "EO"),
        ("state_controls_eo", "regression", "state", "EO"),
        ("state_ssl_mae", "regression", "state", "EO"),
        ("state_ssl_cl", "regression", "state", "EO"),
        ("state_ssl_noalign", "regression", "state", "EO"),
        ("state_ec", "regression", "state", "EC"),
        ("state_all", "regression", "state", "ALL"),
        ("state_cls_eo", "classification", "state", "EO"),
        ("ssl_align_regression_trait_eo_seed0", "regression", "trait", "EO"),
        ("ssl_align_regression_bis_eo_seed0", "regression", "bis", "EO"),
        ("ssl_align_regression_trait_ec_seed0", "regression", "trait", "EC"),
        ("ssl_align_classification_trait_eo_seed0", "classification", "trait", "EO"),
    ]
    outdir = RES / "tables"
    outdir.mkdir(exist_ok=True)
    for run, task, target, block in specs:
        df = table_for(run, task, target, block)
        if df.empty:
            print(f"[skip] {run}")
            continue
        df = df.sort_values("spearman" if task == "regression" else "auc", ascending=False)
        path = outdir / f"{run}.csv"
        df.to_csv(path, index=False)
        cols = ["variant", "spearman", "mae", "ci_low", "ci_high", "p_perm", "q_bh"]
        if task == "classification":
            cols = ["variant", "auc", "balanced_accuracy", "ci_low", "ci_high", "p_perm", "q_bh"]
        print(f"\n## {target.upper()} / {block} / {task}")
        print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Ablation table
    abl = []
    for label, run, variant in [
        ("random encoder", "state_controls_eo", "scratch_linear_subject"),
        ("MAE only", "state_ssl_mae", "ssl_linear_subject"),
        ("Contrastive only", "state_ssl_cl", "ssl_linear_subject"),
        ("MAE+CL", "state_ssl_noalign", "ssl_linear_subject"),
        ("MAE+CL+CORAL", "state_controls_eo", "ssl_linear_subject"),
    ]:
        m = load_run(run)
        if not m:
            continue
        met = m["metrics"].get(variant)
        if not met:
            continue
        ci = met.get("spearman_ci") or [np.nan, np.nan, np.nan]
        abl.append(
            {
                "pretraining": label,
                "readout": variant,
                "spearman": met["spearman"],
                "ci_low": ci[1],
                "ci_high": ci[2],
                "p_perm": met.get("permutation", {}).get("p_value"),
            }
        )
    if abl:
        df = pd.DataFrame(abl)
        df.to_csv(outdir / "ablation.csv", index=False)
        print("\n## Ablation (STAI-S, EO, linear probe)")
        print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
