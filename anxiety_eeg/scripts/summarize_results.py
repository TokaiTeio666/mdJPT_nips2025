"""Collect all results/*/metrics.json into one flat table."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rows = []
for p in sorted((ROOT / "results").glob("*/metrics.json")):
    m = json.loads(p.read_text(encoding="utf-8"))
    for variant, met in m.get("metrics", {}).items():
        row = {
            "run": p.parent.name,
            "ssl": m.get("ssl_name"),
            "seed": m.get("seed"),
            "task": m.get("task"),
            "target": m.get("target"),
            "variant": variant,
        }
        for k in ("pearson", "spearman", "mae", "rmse", "r2", "auc", "balanced_accuracy",
                  "f1", "sensitivity", "specificity", "auprc"):
            if k in met:
                row[k] = met[k]
        row["perm_p"] = met.get("permutation", {}).get("p_value")
        row["ci_low"] = (met.get("spearman_ci") or met.get("auc_ci") or [None, None, None])[1]
        row["ci_high"] = (met.get("spearman_ci") or met.get("auc_ci") or [None, None, None])[2]
        rows.append(row)

df = pd.DataFrame(rows)
out = ROOT / "results" / "summary_all.csv"
df.to_csv(out, index=False)
print(f"wrote {out}  ({len(df)} rows)")
if len(df):
    cols = ["run", "variant", "target", "task", "spearman", "auc", "mae", "perm_p", "ci_low", "ci_high"]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
