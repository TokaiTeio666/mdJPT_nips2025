"""Verify that numbers quoted in the report match saved metrics exactly."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# results/<run>/metrics.json -> metrics[<variant>][<key>]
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
    ("state_ssl_noalign", "ssl_linear_subject", "mae", 8.03),
    ("state_ssl_shuffle", "ssl_linear_subject", "spearman", 0.270),
    ("state_ec", "ssl_linear_subject", "spearman", 0.213),
    ("state_all", "ssl_linear_subject", "spearman", 0.172),
    ("state_seed1", "ssl_linear_subject", "spearman", 0.185),
    ("ssl_align_regression_trait_eo_seed0", "ssl_linear_subject", "spearman", 0.118),
    ("ssl_align_regression_bis_eo_seed0", "ssl_linear_subject", "spearman", 0.042),
    ("ssl_align_regression_bis_eo_seed0", "ssl_finetune", "spearman", -0.356),
]

# results/improved/regression_<run>_seed0.json -> top-level key
REG_CHECKS = [
    ("regression_ssl_noalign_seed0.json", "spearman", 0.384),
    ("regression_ssl_noalign_seed0.json", "mae", 8.033),
    ("regression_ssl_noalign_seed0.json", "mse", 97.689),
    ("regression_ssl_noalign_seed0.json", "r2", 0.084),
    ("regression_ssl_align_seed0.json", "spearman", 0.364),
    ("regression_ssl_align_seed0.json", "mse", 98.402),
    ("regression_ssl_noalign_seed1.json", "spearman", 0.165),
    ("regression_ssl_noalign_seed1.json", "mae", 8.38),
    ("regression_ssl_noalign_seed1.json", "mse", 117.421),
]

# results/improved/classification_aperiodic.csv -> columns
CLS_CHECKS = {"auc": 0.727, "balanced_accuracy": 0.657, "accuracy": 0.651}

# results/improved_corrected/summary.json -> nested keys
CORR_CHECKS = [
    (("exclude5", "spearman"), 0.419),
    (("exclude5", "mae"), 8.20),
    (("exclude5", "mse"), 103.434),
    (("exclude5", "permutation", "p_value"), 0.0031),
    (("corrected_retrain_seed0", "spearman"), 0.062),
    (("corrected_retrain_seed0", "mae"), 12.03),
    (("corrected_retrain_seed0", "mse"), 249.1),
    (("classification_corrected", "auc_mean"), 0.721),
    (("classification_corrected", "auc_sd"), 0.014),
    (("classification_corrected", "balanced_accuracy_mean"), 0.664),
    (("classification_corrected", "balanced_accuracy_sd"), 0.017),
]

# results/handoff_baseline/metrics.json -> variants["both, alpha 8-13, abs"]
HANDOFF_CHECKS = [
    ("spearman", 0.211),
    ("mae", 8.240),
    ("mse", 109.6),
]

TOL = 0.006

# results/multiclass/summary.json -> top-level key (primary multiclass task)
MULTICLASS_CHECKS = [
    ("macro_auc_mean", 0.605),
    ("macro_auc_sd", 0.048),
    ("balanced_accuracy_mean", 0.401),
    ("balanced_accuracy_sd", 0.060),
    ("cohen_kappa_mean", 0.104),
    ("ordinal_mae_mean", 0.741),
]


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

    for fname, key, expect in REG_CHECKS:
        p = ROOT / "results" / "improved" / fname
        if not p.exists():
            print(f"MISSING {p}")
            bad += 1
            continue
        got = json.loads(p.read_text(encoding="utf-8"))[key]
        if abs(got - expect) > TOL:
            print(f"MISMATCH {fname} {key}: got {got:.3f}, report says {expect:.3f}")
            bad += 1

    p = ROOT / "results" / "improved" / "classification_aperiodic.csv"
    if p.exists():
        df = pd.read_csv(p)
        for key, expect in CLS_CHECKS.items():
            got = float(df[key].mean())
            if abs(got - expect) > TOL:
                print(f"MISMATCH classification mean {key}: got {got:.3f}, report says {expect:.3f}")
                bad += 1
    else:
        print(f"MISSING {p}")
        bad += 1

    p = ROOT / "results" / "improved_corrected" / "summary.json"
    if p.exists():
        s = json.loads(p.read_text(encoding="utf-8"))
        for path, expect in CORR_CHECKS:
            got = s
            for key in path:
                got = got[key]
            got = float(got)
            if abs(got - expect) > TOL:
                print(f"MISMATCH corrected {'.'.join(path)}: got {got:.3f}, report says {expect:.3f}")
                bad += 1
    else:
        print(f"MISSING {p}")
        bad += 1

    p = ROOT / "results" / "handoff_baseline" / "metrics.json"
    if p.exists():
        h = json.loads(p.read_text(encoding="utf-8"))
        for key, expect in HANDOFF_CHECKS:
            got = h["variants"]["both, alpha 8-13, abs"][key]
            if abs(float(got) - expect) > TOL:
                print(f"MISMATCH handoff baseline {key}: got {got:.3f}, report says {expect:.3f}")
                bad += 1
    else:
        print(f"MISSING {p}")
        bad += 1

    p = ROOT / "results" / "multiclass" / "summary.json"
    if p.exists():
        s = json.loads(p.read_text(encoding="utf-8"))
        for key, expect in MULTICLASS_CHECKS:
            got = float(s[key])
            if abs(got - expect) > TOL:
                print(f"MISMATCH multiclass {key}: got {got:.3f}, report says {expect:.3f}")
                bad += 1
        # per-seed macro-AUC values quoted in table 3a
        per_seed = s["per_seed"]
        for seed, expect in enumerate([0.645, 0.643, 0.561, 0.546, 0.629]):
            got = float(per_seed[seed]["macro_auc"])
            if abs(got - expect) > TOL:
                print(f"MISMATCH multiclass seed{seed} macro_auc: got {got:.3f}, report says {expect:.3f}")
                bad += 1
    else:
        print(f"MISSING {p}")
        bad += 1

    total = (len(CHECKS) + len(REG_CHECKS) + len(CLS_CHECKS) + len(CORR_CHECKS)
             + len(HANDOFF_CHECKS) + len(MULTICLASS_CHECKS) + 5)
    print(f"{total - bad}/{total} report numbers verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
