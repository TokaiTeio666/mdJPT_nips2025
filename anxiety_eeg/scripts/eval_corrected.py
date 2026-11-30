"""Evaluate the final model and the aperiodic classifier on the corrected
prompt-aligned timeline.

The only change versus the original pipeline is that ``block_onsets`` for the
five shifted ds007609 subjects are taken from the in-file Beep annotations.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import exp_improve as E  # noqa: E402
import probe_oof as P  # noqa: E402
import run_improved as R  # noqa: E402
from anxiety_eeg.data import load_all_processed  # noqa: E402
from anxiety_eeg.features import aperiodic_features  # noqa: E402
from anxiety_eeg.metrics import bootstrap_ci, permutation_test, regression_metrics  # noqa: E402
from anxiety_eeg.windows import build_window_cache, subset_by_block  # noqa: E402

OUT = ROOT / "results" / "improved_corrected"
OUT.mkdir(parents=True, exist_ok=True)


def corrected_aperiodic(processed_root="data/processed_corrected"):
    path = ROOT / "data" / "processed" / "aperiodic_w4_s2_eo_corrected.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    processed = load_all_processed(ROOT / processed_root)
    cache = subset_by_block(build_window_cache(processed), 0)
    feats = {s: aperiodic_features(cache.x[s], cache.sfreq) for s in cache.subjects}
    np.savez_compressed(path, **feats)
    return feats


def classification(X, y, subjects, seeds=range(5)):
    rows, all_pred = [], []
    for seed in seeds:
        folds = E.folds_for(seed)
        preds, fold_of, true_label = {}, {}, {}
        aucs, baccs, accs = [], [], []
        for k, (tr, te) in enumerate(folds):
            thr = float(np.median([y[s] for s in tr]))
            ytr = np.array([int(y[s] >= thr) for s in tr])
            yte = np.array([int(y[s] >= thr) for s in te])
            tri = [subjects.index(s) for s in tr]
            tei = [subjects.index(s) for s in te]
            p, _ = R._nested_logit(X, y, tri, tei, ytr)
            for s, v in zip(te, p):
                preds[s] = float(v)
                fold_of[s] = k
                true_label[s] = int(y[s] >= thr)
            if len(np.unique(yte)) > 1:
                aucs.append(roc_auc_score(yte, p))
            baccs.append(balanced_accuracy_score(yte, (p >= np.median(p)).astype(int)))
            accs.append(float(np.mean((p >= np.median(p)).astype(int) == yte)))
        obs = float(np.mean(aucs))
        rng = np.random.default_rng(0)
        null = np.empty(2000)
        for i in range(2000):
            vals = []
            for tr, te in folds:
                yte = np.array([true_label[s] for s in te])
                if len(np.unique(yte)) < 2:
                    continue
                pte = np.array([preds[s] for s in te])
                vals.append(roc_auc_score(rng.permutation(yte), pte))
            null[i] = np.mean(vals)
        null = null[np.isfinite(null)]
        center = float(null.mean())
        p_perm = float((1 + np.sum(np.abs(null - center) >= abs(obs - center))) / (1 + len(null)))
        rows.append({"seed": seed, "auc": obs, "balanced_accuracy": float(np.mean(baccs)),
                     "accuracy": float(np.mean(accs)), "perm_p": p_perm})
        print(f"  seed{seed} AUC={obs:.3f} bacc={np.mean(baccs):.3f} acc={np.mean(accs):.3f} p={p_perm:.4f}", flush=True)
        for s in subjects:
            all_pred.append({"seed": seed, "subject": s, "label": true_label[s], "prob": preds[s]})
    pd.DataFrame(rows).to_csv(OUT / "classification_aperiodic_corrected.csv", index=False)
    pd.DataFrame(all_pred).to_csv(OUT / "classification_aperiodic_corrected_preds.csv", index=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ssl_noalign_corr")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    y = {s: float(ph.loc[s, "stai_state"]) for s in ph.index}
    folds = E.folds_for(args.seed)

    print(f"== regression: {args.run}, fold seed {args.seed} ==")
    F = E.load_set(args.run, args.seed, "eo")
    outer, _ = P.probe(F, y, folds)
    subj = sorted(y)
    yy = np.array([y[s] for s in subj])
    pp = np.array([outer[s] for s in subj])
    m = regression_metrics(yy, pp)
    ci = bootstrap_ci(yy, pp, "regression", "spearman", n_boot=5000, seed=0)
    perm = permutation_test(yy, pp, "regression", "spearman", n_perm=10000)
    print(f"rho={m['spearman']:+.3f} p={perm['p_value']:.4f} mae={m['mae']:.2f} "
          f"mse={m['rmse']**2:.1f} ci=[{ci[1]:.3f},{ci[2]:.3f}]")
    with open(OUT / f"regression_{args.run}_seed{args.seed}.json", "w", encoding="utf-8") as f:
        json.dump({**m, "mse": m["rmse"] ** 2, "spearman_ci": list(ci),
                   "permutation": perm, "predictions": {s: float(outer[s]) for s in subj}},
                  f, ensure_ascii=False, indent=2, default=float)

    print("== classification: corrected aperiodic features, 5 fold seeds ==")
    feats = corrected_aperiodic()
    X = np.stack([feats[s].mean(0) for s in subj])
    classification(X, y, subj)


if __name__ == "__main__":
    main()
