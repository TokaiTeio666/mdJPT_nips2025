"""Improved downstream suite: hyper-parameter search, aperiodic classifier,
final regression model.  Saves results under ``results/improved``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import exp_improve as E  # noqa: E402
import probe_oof as P  # noqa: E402
from anxiety_eeg.data import load_all_processed  # noqa: E402
from anxiety_eeg.features import aperiodic_features  # noqa: E402
from anxiety_eeg.metrics import bootstrap_ci, permutation_test, regression_metrics  # noqa: E402
from anxiety_eeg.windows import build_window_cache, subset_by_block  # noqa: E402

OUT = ROOT / "results" / "improved"
OUT.mkdir(parents=True, exist_ok=True)


def load_aperiodic(block="eo"):
    path = ROOT / f"data/processed/aperiodic_w4_s2_{block}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    processed = load_all_processed(ROOT / "data/processed")
    cache = build_window_cache(processed)
    cache = cache if block == "all" else subset_by_block(cache, 0 if block == "eo" else 1)
    feats = {s: aperiodic_features(cache.x[s], cache.sfreq) for s in cache.subjects}
    np.savez_compressed(path, **feats)
    return feats


def nested_regression(F, y, folds, factories):
    """Select one factory per outer fold by 5-fold grouped inner CV Spearman."""
    outer, inner = {}, []
    for k, (tr, te) in enumerate(folds):
        Xtr, Xte = E.mat(F[k], tr, "mean"), E.mat(F[k], te, "mean")
        ytr = np.array([y[s] for s in tr])
        gkf = GroupKFold(n_splits=min(5, len(tr)))
        best, best_score, best_parts = None, -np.inf, None
        for name, fn in factories:
            vals, parts = [], []
            for itr, iva in gkf.split(Xtr, ytr, np.arange(len(tr))):
                p = np.asarray(fn().fit(Xtr[itr], ytr[itr]).predict(Xtr[iva])).ravel()
                vals.append(stats.spearmanr(ytr[iva], p)[0])
                parts.append((iva, p))
            s = float(np.nanmean(vals))
            if s > best_score:
                best, best_score, best_parts = name, s, parts
        d = {}
        for iva, p in best_parts:
            for i, v in zip(iva, p):
                d[tr[i]] = float(v)
        inner.append(d)
        p = np.asarray(dict(factories)[best]().fit(Xtr, ytr).predict(Xte)).ravel()
        for s, v in zip(te, p):
            outer[s] = float(v)
    return outer, inner


def model_grid():
    return {
        "Ridge": [(f"ridge{a:g}", lambda a=a: make_pipeline(StandardScaler(), Ridge(alpha=a)))
                  for a in [0.1, 1, 10, 100, 1000]],
        "PLS": [(f"pls{n}", lambda n=n: make_pipeline(StandardScaler(), PLSRegression(n_components=n)))
                for n in [1, 2, 3, 4, 5, 6, 8]],
        "SVR": [(f"svr{C:g}", lambda C=C: make_pipeline(StandardScaler(), SVR(C=C, kernel="rbf", gamma="scale")))
                for C in [0.03, 0.1, 0.3, 1, 3, 10]],
        "ElasticNet": [(f"enet{a:g}_{l:g}", lambda a=a, l=l: make_pipeline(
            StandardScaler(), ElasticNet(alpha=a, l1_ratio=l, max_iter=20000)))
            for a in [0.01, 0.03, 0.1, 0.3] for l in [0.2, 0.5, 0.9]],
        "PCA+Ridge": [(f"pca{n}_r{a:g}", lambda n=n, a=a: make_pipeline(
            StandardScaler(), PCA(n_components=n), Ridge(alpha=a)))
            for n in [4, 8, 16, 32] for a in [1, 10, 100]],
    }


def regression_suite(y, seed=0):
    folds = E.folds_for(seed)
    rows = []
    for run in ["ssl_align", "ssl_noalign"]:
        F = E.load_set(run, seed, "eo")
        for fam, grid in model_grid().items():
            outer, inner = nested_regression(F, y, folds, grid)
            subj = sorted(y)
            m = regression_metrics(np.array([y[s] for s in subj]),
                                   np.array([outer[s] for s in subj]))
            rows.append({"run": run, "family": fam, "spearman": m["spearman"],
                         "pearson": m["pearson"], "mae": m["mae"],
                         "mse": m["rmse"] ** 2, "r2": m["r2"]})
            print(f"  {run:11s} {fam:11s} rho={m['spearman']:+.3f} mae={m['mae']:.2f} mse={m['rmse']**2:.1f}", flush=True)
        # chosen model: Ridge with exact 5-fold inner alpha selection
        outer, inner = P.probe(F, y, folds)
        subj = sorted(y)
        yy = np.array([y[s] for s in subj])
        pp = np.array([outer[s] for s in subj])
        m = regression_metrics(yy, pp)
        ci = bootstrap_ci(yy, pp, "regression", "spearman", n_boot=5000, seed=0)
        perm = permutation_test(yy, pp, "regression", "spearman", n_perm=10000)
        chosen = {"run": run, **m, "mse": m["rmse"] ** 2, "spearman_ci": list(ci),
                  "permutation": perm, "predictions": {s: float(outer[s]) for s in subj}}
        print(f"  FINAL {run:11s} rho={m['spearman']:+.3f} p={perm['p_value']:.4f} "
              f"mae={m['mae']:.2f} mse={m['rmse']**2:.1f}", flush=True)
        with open(OUT / f"regression_{run}_seed{seed}.json", "w", encoding="utf-8") as f:
            json.dump(chosen, f, ensure_ascii=False, indent=2, default=float)
    pd.DataFrame(rows).to_csv(OUT / f"tuning_table_seed{seed}.csv", index=False)
    return rows


def _nested_logit(X, y, tr, te, labels_train):
    """Inner-select (PCA n, C) by grouped CV AUC; return test probabilities."""
    Xtr, Xte = X[tr], X[te]
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(Xtr, labels_train, np.arange(len(Xtr))))
    best, best_score = None, -np.inf
    for n in [4, 8, 16, 32]:
        for c in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]:
            vals = []
            for itr, iva in splits:
                if len(np.unique(labels_train[iva])) < 2:
                    continue
                p = make_pipeline(StandardScaler(), PCA(n_components=min(n, len(itr) - 1)),
                                  LogisticRegression(C=c, max_iter=5000, class_weight="balanced")
                                  ).fit(Xtr[itr], labels_train[itr]).predict_proba(Xtr[iva])[:, 1]
                vals.append(roc_auc_score(labels_train[iva], p))
            s = float(np.nanmean(vals))
            if s > best_score:
                best, best_score = (n, c), s
    n, c = best
    model = make_pipeline(StandardScaler(), PCA(n_components=min(n, len(Xtr) - 1)),
                          LogisticRegression(C=c, max_iter=5000, class_weight="balanced")
                          ).fit(Xtr, labels_train)
    return model.predict_proba(Xte)[:, 1], best


def classification_suite(y, feats_name="aperiodic", blocks=("eo",), seeds=range(5)):
    subjects = sorted(y)
    X = np.stack([feats_name_feats[feats_name][s].mean(0) for s in subjects])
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
            p, chosen = _nested_logit(X, y, tri, tei, ytr)
            for s, v in zip(te, p):
                preds[s] = float(v)
                fold_of[s] = k
                true_label[s] = int(y[s] >= thr)
            if len(np.unique(yte)) > 1:
                aucs.append(roc_auc_score(yte, p))
            # prior-matched threshold: top half of the test scores (equal priors)
            baccs.append(balanced_accuracy_score(yte, (p >= np.median(p)).astype(int)))
            accs.append(float(np.mean((p >= np.median(p)).astype(int) == yte)))
        obs = float(np.mean(aucs))
        # within-fold permutation on the fixed predictions
        rng = np.random.default_rng(0)
        null = np.empty(2000)
        for i in range(2000):
            vals = []
            for k, (tr, te) in enumerate(folds):
                yte = np.array([true_label[s] for s in te])
                if len(np.unique(yte)) < 2:
                    continue
                pte = np.array([preds[s] for s in te])
                vals.append(roc_auc_score(rng.permutation(yte), pte))
            null[i] = np.mean(vals)
        null = null[np.isfinite(null)]
        center = float(null.mean())
        p_perm = float((1 + np.sum(np.abs(null - center) >= abs(obs - center))) / (1 + len(null)))
        row = {"seed": seed, "auc": obs, "balanced_accuracy": float(np.mean(baccs)),
               "accuracy": float(np.mean(accs)), "perm_p": p_perm,
               "auc_folds": aucs, "bacc_folds": baccs}
        rows.append(row)
        print(f"  seed{seed} AUC={obs:.3f} bacc={np.mean(baccs):.3f} "
              f"acc={np.mean(accs):.3f} perm_p={p_perm:.4f}", flush=True)
        for s in subjects:
            all_pred.append({"seed": seed, "subject": s, "y_true": y[s],
                             "label": true_label[s], "prob": preds[s]})
    pd.DataFrame(rows).to_csv(OUT / f"classification_{feats_name}.csv", index=False)
    pd.DataFrame(all_pred).to_csv(OUT / f"classification_{feats_name}_preds.csv", index=False)
    return rows


if __name__ == "__main__":
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    y = {s: float(ph.loc[s, "stai_state"]) for s in ph.index}
    feats_name_feats = {"aperiodic": load_aperiodic("eo"), "bandpower": E.load_bp("eo")}

    print("== regression tuning suite (seed 0) ==")
    regression_suite(y, 0)
    print("== classification suite: aperiodic features, 5 fold seeds ==")
    classification_suite(y, "aperiodic", seeds=range(5))
    print("== classification baseline: bandpower, seed 0-1 ==")
    classification_suite(y, "bandpower", seeds=[0, 1])
