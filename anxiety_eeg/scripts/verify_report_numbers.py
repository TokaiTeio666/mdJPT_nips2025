"""Verify that numbers quoted in the report match metrics.json exactly."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECKS = [
    ("state_controls_eo", "ssl_linear_subject", "spearman", 0.364),
    ("state_controls_eo", "ssl_linear_subject", "mae", 8.09),
    ("state_controls_eo", "ssl_linear_subject", "pearson", 0.335),
    ("state_controls_eo", "ssl_linear_subject", "r2", 0.077),
    ("state_controls_eo", "scratch_linear_subject", "spearman", -0.050),
    ("state_controls_eo", "bp_subject", "spearman", 0.048),
    ("state_controls_eo", "demo", "spearman", -0.060),
    ("state_ssl_mae", "ssl_linear_subject", "spearman", 0.233),
    ("state_ssl_cl", "ssl_linear_subject", "spearman", 0.303),
    ("state_ssl_noalign", "ssl_linear_subject", "spearman", 0.384),
    ("state_ssl_shuffle", "ssl_linear_subject", "spearman", 0.270),
    ("state_ec", "ssl_linear_subject", "spearman", 0.213),
    ("state_all", "ssl_linear_subject", "spearman", 0.172),
    ("state_seed1", "ssl_linear_subject", "spearman", 0.185),
    ("ssl_align_regression_trait_eo_seed0", "ssl_linear_subject", "spearman", 0.118),
    ("ssl_align_regression_bis_eo_seed0", "ssl_linear_subject", "spearman", 0.042),
    ("ssl_align_regression_bis_eo_seed0", "ssl_finetune", "spearman", -0.356),
]

TOL = 0.006


def main() -> int:
    bad = 0
    for run, var, key, expect in CHECKS:
        p = ROOT / "results" / run / "metrics.json"
        if not p.exists():
            print(f"MISSING {p}")
            bad += 1
            continue
        met = json.loads(p.read_text(encoding="utf-8"))["metrics"][var]
        got = met[key]
        if abs(got - expect) > TOL:
            print(f"MISMATCH {run} {var} {key}: got {got:.3f}, report says {expect:.3f}")
            bad += 1
    print(f"{len(CHECKS) - bad}/{len(CHECKS)} report numbers verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
