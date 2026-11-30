"""Final, leakage-safe evaluation of the improved downstream pipeline.

Pipeline (per outer fold):
  fold-specific SSL features -> subject mean -> Ridge (alpha by inner grouped CV)
  -> optional cross-objective z-score ensemble
  -> affine calibration fitted on inner OOF predictions
  -> continuous STAI-S prediction; classification at the training-fold median.

Everything that touches labels (alpha, ensemble scaling, calibration, class
threshold) is fitted on training subjects only.  Outputs results/final_state/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import exp_improve as E  # noqa: E402
from anxiety_eeg.metrics import bootstrap_ci, regression_metrics  # noqa: E402

OUT = ROOT / "results" / "final_state"


def per_fold_outer(outer, folds):
    return [{s: outer[s] for s in te} for tr, te in folds]


def run_pipeline(y, folds, sources, keys, label):
    """sources[key] = (outer dict, inner_by_fold list).  Returns result dict."""
    outer_z, inner_z = {}, []
    cal = {}
    for k, (tr, te) in enumerate(folds):
        ztr_list, zte_list = [], []
        for key in keys:
            ptr = np.array([sources[key][1][k][s] for s in tr])
            mu, sd = ptr.mean(), ptr.std() + 1e-9
            ztr_list.append((ptr - mu) / sd)
            zte_list.append((np.array([sources[key][0][s] for s in te]) - mu) / sd)
        ztr = np.mean(ztr_list, axis=0)
        zte = np.mean(zte_list, axis=0)
        inner_z.append({s: float(ztr[i]) for i, s in enumerate(tr)})
        for s, v in zip(te, zte):
            outer_z[s] = float(v)
        b, a = np.polyfit(ztr, np.array([y[s] for s in tr]), 1)
        for s in tr:
            cal[s] = a + b * inner_z[k][s]
        for s in te:
            cal[s] = a + b * outer_z[s]

    subj = sorted(y)
    yy = np.array([y[s] for s in subj])
    pp = np.array([cal[s] for s in subj])
    reg = regression_metrics(yy, pp)
    ci = bootstrap_ci(yy, pp, "regression", "spearman", n_boot=5000, seed=0)
    perm = E.__dict__.get("permutation_test")
    from anxiety_eeg.metrics import permutation_test

    reg_perm = permutation_test(yy, pp, "regression", "spearman", n_perm=10000)

    # Classification at the training-fold median (label-free w.r.t. test).
    baccs, aucs, accs = [], [], []
    for k, (tr, te) in enumerate(folds):
        thr = float(np.median([y[s] for s in tr]))
        ytr_b = np.array([int(y[s] >= thr) for s in tr])
        yte_b = np.array([int(y[s] >= thr) for s in te])
        pte = np.array([cal[s] for s in te])
        baccs.append(balanced_accuracy_score(yte_b, (pte >= thr).astype(int)))
        accs.append(float(np.mean((pte >= thr).astype(int) == yte_b)))
        sign = 1.0 if stats.spearmanr(np.array([y[s] for s in tr]),
                                      np.array([cal[s] for s in tr]))[0] >= 0 else -1.0
        if len(np.unique(yte_b)) > 1:
            aucs.append(roc_auc_score(yte_b, sign * pte))

    # Within-fold permutation for classification AUC.
    rng = np.random.default_rng(0)
    obs_auc = float(np.mean(aucs)) if aucs else float("nan")
    null = np.empty(3000)
    for i in range(3000):
        vals = []
        for k, (tr, te) in enumerate(folds):
            thr = float(np.median([y[s] for s in tr]))
            yte_b = np.array([int(y[s] >= thr) for s in te])
            if len(np.unique(yte_b)) < 2:
                continue
            pte = np.array([cal[s] for s in te])
            vals.append(roc_auc_score(rng.permutation(yte_b), pte))
        null[i] = np.mean(vals) if vals else np.nan
    null = null[np.isfinite(null)]
    center = float(null.mean())
    p_auc = float((1 + np.sum(np.abs(null - center) >= abs(obs_auc - center))) / (1 + len(null)))

    # Fold-aware bootstrap CI for mean within-fold AUC.
    boot = []
    for _ in range(3000):
        vals = []
        for k, (tr, te) in enumerate(folds):
            thr = float(np.median([y[s] for s in tr]))
            yte_b = np.array([int(y[s] >= thr) for s in te])
            pte = np.array([cal[s] for s in te])
            if len(np.unique(yte_b)) < 2:
                continue
            take = rng.integers(0, len(yte_b), len(yte_b))
            if len(np.unique(yte_b[take])) < 2:
                continue
            vals.append(roc_auc_score(yte_b[take], pte[take]))
        if vals:
            boot.append(np.mean(vals))
    auc_ci = [obs_auc, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    res = {
        "label": label,
        "keys": keys,
        "regression": {
            **reg,
            "spearman_ci": list(ci),
            "permutation": reg_perm,
            "mse": float(reg["rmse"] ** 2),
        },
        "classification": {
            "auc": obs_auc,
            "auc_ci": auc_ci,
            "balanced_accuracy": float(np.mean(baccs)),
            "accuracy": float(np.mean(accs)),
            "auc_perm_p": p_auc,
        },
        "predictions": {s: float(cal[s]) for s in subj},
    }
    print(f"{label:34s} rho={reg['spearman']:+.3f} p={reg_perm['p_value']:.4f} "
          f"mae={reg['mae']:.2f} mse={reg['rmse']**2:.1f} | "
          f"bacc={np.mean(baccs):.3f} acc={np.mean(accs):.3f} auc={obs_auc:.3f} p_auc={p_auc:.4f}",
          flush=True)
    return res


def main():
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    y = {s: float(ph.loc[s, "stai_state"]) for s in ph.index}
    OUT.mkdir(parents=True, exist_ok=True)

    all_res = {}
    for seed in [0, 1]:
        folds = E.folds_for(seed)
        print(f"\n===== fold seed {seed} =====", flush=True)
        bp = E.load_bp("eo")
        bp_src = {
            "bp_pca": E.static_source(bp, y, folds, "mean", "pca_ridge"),
            "bp_enet_ms": E.static_source(bp, y, folds, "mean_std", "enet"),
        }
        runs = ["ssl_align"] if seed == 1 else ["ssl_align", "ssl_mae", "ssl_cl", "ssl_noalign"]
        ssl_src = {r: E.ridge_source(E.load_set(r, seed, "eo"), y, folds, "mean") for r in runs}

        res = {}
        # Baselines
        demo = E.static_source({s: np.array([[ph.loc[s, "age"]]], np.float32) for s in ph.index},
                               y, folds, "mean", "ridge")
        res["demo"] = run_pipeline(y, folds, {"demo": demo}, ["demo"], "demographic")
        res["bp_pca"] = run_pipeline(y, folds, bp_src, ["bp_pca"], "bandpower PCA+Ridge")
        res["bp_enet_ms"] = run_pipeline(y, folds, bp_src, ["bp_enet_ms"], "bandpower mean+std ElasticNet")
        for r in runs:
            res[r] = run_pipeline(y, folds, ssl_src, [r], f"{r} Ridge")
        if seed == 0:
            res["ens_ssl"] = run_pipeline(y, folds, ssl_src, runs, "SSL 4-objective ensemble")
            res["ens_ssl_bp"] = run_pipeline(y, folds, {**ssl_src, **bp_src}, ["ssl_align", "bp_pca"], "SSL+bandpower ensemble")
        all_res[seed] = res

    with open(OUT / "metrics_seed0.json", "w", encoding="utf-8") as f:
        json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in all_res[0].items()}, f,
                  ensure_ascii=False, indent=2, default=float)
    with open(OUT / "metrics_seed1.json", "w", encoding="utf-8") as f:
        json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in all_res[1].items()}, f,
                  ensure_ascii=False, indent=2, default=float)

    # Predictions table for the headline model.
    rows = []
    for seed in all_res:
        for name, r in all_res[seed].items():
            for s, p in r["predictions"].items():
                rows.append({"seed": seed, "model": name, "subject": s,
                             "y_true": y[s], "y_pred": p})
    pd.DataFrame(rows).to_csv(OUT / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
