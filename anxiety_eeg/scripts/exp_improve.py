"""Targeted experiments to improve the downstream probe.

All numbers are outer, subject-held-out estimates over the fixed 5 folds.
Inner grouped CV is used for alpha selection, post-hoc calibration and the
classification cut-point, so no test-fold label is ever touched.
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
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anxiety_eeg.metrics import regression_metrics  # noqa: E402

FEAT = ROOT / "data/processed/sslfeat"
ALPHAS = [0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000]


def folds_for(seed=0):
    d = json.loads((ROOT / f"runs/folds/seed{seed}.json").read_text())
    return [(v["train"], v["test"]) for _, v in sorted(d.items(), key=lambda kv: int(kv[0]))]


def load_set(run, seed, block):
    out = {}
    for f in range(5):
        z = np.load(FEAT / run / f"seed{seed}" / block / f"fold{f}.npz", allow_pickle=True)
        out[f] = {k: z[k] for k in z.files if k != "_meta"}
    return out


def load_bp(block):
    z = np.load(ROOT / f"data/processed/bandpower_w4_s2_{block}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files if k != "feature_names"}


def agg(F, kind="mean"):
    if kind == "mean":
        return F.mean(0)
    if kind == "mean_std":
        return np.concatenate([F.mean(0), F.std(0)])
    if kind == "mean_std_q":
        q = np.percentile(F, [10, 50, 90], axis=0)
        return np.concatenate([F.mean(0), F.std(0), q[0], q[1], q[2]])
    raise ValueError(kind)


def mat(F, subs, kind):
    return np.stack([agg(F[s], kind) for s in subs])


def _inner_splits(n):
    return list(GroupKFold(n_splits=min(4, n)).split(np.zeros((n, 1)), np.zeros(n), np.arange(n)))


def _tune_ridge(X, y):
    splits = _inner_splits(len(y))
    scores, inner = {}, {}
    for a in ALPHAS:
        vals, parts = [], []
        for itr, iva in splits:
            sc = StandardScaler().fit(X[itr])
            p = Ridge(alpha=a).fit(sc.transform(X[itr]), y[itr]).predict(sc.transform(X[iva]))
            parts.append((iva, p))
            vals.append(stats.spearmanr(y[iva], p)[0])
        scores[a] = float(np.nanmean(vals))
        inner[a] = parts
    best = max(scores, key=scores.get)
    return best, scores[best], inner[best]


def _pack_parts(parts, tr):
    d = {}
    for iva, p in parts:
        for i, v in zip(iva, p):
            d[tr[i]] = float(v)
    return d


def ridge_source(F_by_fold, y, folds, kind="mean"):
    outer, inner_by_fold = {}, []
    for k, (tr, te) in enumerate(folds):
        Xtr, Xte = mat(F_by_fold[k], tr, kind), mat(F_by_fold[k], te, kind)
        ytr = np.array([y[s] for s in tr])
        a, _, parts = _tune_ridge(Xtr, ytr)
        inner_by_fold.append(_pack_parts(parts, tr))
        sc = StandardScaler().fit(Xtr)
        p = Ridge(alpha=a).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
        for s, v in zip(te, p):
            outer[s] = float(v)
    return outer, inner_by_fold


def static_source(feats, y, folds, kind="mean", model="ridge"):
    outer, inner_by_fold = {}, []
    for k, (tr, te) in enumerate(folds):
        Xtr, Xte = mat(feats, tr, kind), mat(feats, te, kind)
        ytr = np.array([y[s] for s in tr])
        splits = _inner_splits(len(tr))
        if model == "ridge":
            best, _, parts = _tune_ridge(Xtr, ytr)
            pipe = make_pipeline(StandardScaler(), Ridge(alpha=best)).fit(Xtr, ytr)
        elif model == "pca_ridge":
            best, best_s, parts = None, -np.inf, None
            for n in [4, 8, 12, 16, 24, 32]:
                for a in [0.3, 1, 3, 10, 30, 100]:
                    vals, parts_all = [], []
                    for itr, iva in splits:
                        pp = make_pipeline(StandardScaler(), PCA(n_components=min(n, len(itr) - 1)),
                                           Ridge(alpha=a)).fit(Xtr[itr], ytr[itr]).predict(Xtr[iva])
                        vals.append(stats.spearmanr(ytr[iva], pp)[0])
                        parts_all.append((iva, pp))
                    s = float(np.nanmean(vals))
                    if np.isfinite(s) and s > best_s:
                        best, best_s, parts = (n, a), s, parts_all
            n, a = best
            pipe = make_pipeline(StandardScaler(), PCA(n_components=min(n, len(tr) - 1)),
                                 Ridge(alpha=a)).fit(Xtr, ytr)
        elif model == "enet":
            best, best_s, parts = None, -np.inf, None
            for a in [0.003, 0.01, 0.03, 0.1, 0.3]:
                for l1 in [0.2, 0.5, 0.9]:
                    vals, parts_all = [], []
                    for itr, iva in splits:
                        pp = make_pipeline(StandardScaler(), ElasticNet(alpha=a, l1_ratio=l1,
                                                                       max_iter=20000)).fit(Xtr[itr], ytr[itr]).predict(Xtr[iva])
                        vals.append(stats.spearmanr(ytr[iva], pp)[0])
                        parts_all.append((iva, pp))
                    s = float(np.nanmean(vals))
                    if np.isfinite(s) and s > best_s:
                        best, best_s, parts = (a, l1), s, parts_all
            a, l1 = best
            pipe = make_pipeline(StandardScaler(), ElasticNet(alpha=a, l1_ratio=l1, max_iter=20000)).fit(Xtr, ytr)
        elif model == "pls":
            best, best_s, parts = None, -np.inf, None
            for n in [1, 2, 3, 4, 5, 6, 8, 10]:
                vals, parts_all = [], []
                for itr, iva in splits:
                    pp = np.asarray(make_pipeline(StandardScaler(), PLSRegression(n_components=n))
                                    .fit(Xtr[itr], ytr[itr]).predict(Xtr[iva])).ravel()
                    vals.append(stats.spearmanr(ytr[iva], pp)[0])
                    parts_all.append((iva, pp))
                s = float(np.nanmean(vals))
                if np.isfinite(s) and s > best_s:
                    best, best_s, parts = n, s, parts_all
            pipe = make_pipeline(StandardScaler(), PLSRegression(n_components=best)).fit(Xtr, ytr)
        else:
            raise ValueError(model)
        inner_by_fold.append(_pack_parts(parts, tr))
        p = np.asarray(pipe.predict(Xte)).ravel()
        for s, v in zip(te, p):
            outer[s] = float(v)
    return outer, inner_by_fold


def combine_source(fold_feats_list, y, folds, kind="mean", model="ridge"):
    """``fold_feats_list``: one fold-indexed feature dict per block."""
    outer, inner_by_fold = {}, []
    for k, (tr, te) in enumerate(folds):
        Xtr = np.concatenate([mat(f[k], tr, kind) for f in fold_feats_list], axis=1)
        Xte = np.concatenate([mat(f[k], te, kind) for f in fold_feats_list], axis=1)
        ytr = np.array([y[s] for s in tr])
        if model == "ridge":
            a, _, parts = _tune_ridge(Xtr, ytr)
            pipe = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(Xtr, ytr)
        elif model == "pls":
            splits = _inner_splits(len(tr))
            best, best_s, parts = None, -np.inf, None
            for n in [1, 2, 3, 4, 5, 6, 8, 10]:
                vals, parts_all = [], []
                for itr, iva in splits:
                    pp = np.asarray(make_pipeline(StandardScaler(), PLSRegression(n_components=n))
                                    .fit(Xtr[itr], ytr[itr]).predict(Xtr[iva])).ravel()
                    vals.append(stats.spearmanr(ytr[iva], pp)[0])
                    parts_all.append((iva, pp))
                s = float(np.nanmean(vals))
                if np.isfinite(s) and s > best_s:
                    best, best_s, parts = n, s, parts_all
            pipe = make_pipeline(StandardScaler(), PLSRegression(n_components=best)).fit(Xtr, ytr)
        else:
            raise ValueError(model)
        inner_by_fold.append(_pack_parts(parts, tr))
        p = np.asarray(pipe.predict(Xte)).ravel()
        for s, v in zip(te, p):
            outer[s] = float(v)
    return outer, inner_by_fold


def rank(z):
    return stats.rankdata(z) / len(z)


def evaluate(y, folds, outer, inner_by_fold, label=""):
    subj = sorted(y)
    yy = np.array([y[s] for s in subj])
    pp = np.array([outer[s] for s in subj])
    m = regression_metrics(yy, pp)

    cal = {}
    baccs, baccs_cal, aucs = [], [], []
    for k, (tr, te) in enumerate(folds):
        ptr = np.array([inner_by_fold[k][s] for s in tr])
        ytr = np.array([y[s] for s in tr])
        b, a = np.polyfit(ptr, ytr, 1)
        for s in tr:
            cal[s] = a + b * inner_by_fold[k][s]
        for s in te:
            cal[s] = a + b * outer[s]
        thr_med = np.median(ytr)
        ytr_b = np.array([int(y[s] >= thr_med) for s in tr])
        yte_b = np.array([int(y[s] >= thr_med) for s in te])
        pte = np.array([outer[s] for s in te])
        thr = float(np.median(ptr))
        baccs.append(balanced_accuracy_score(yte_b, (pte >= thr).astype(int)))
        pte_c = np.array([cal[s] for s in te])
        ptc_tr = np.array([cal[s] for s in tr])
        baccs_cal.append(balanced_accuracy_score(yte_b, (pte_c >= np.median(ptc_tr)).astype(int)))
        if len(np.unique(yte_b)) > 1:
            sign = 1.0 if stats.spearmanr(ytr, ptr)[0] >= 0 else -1.0
            aucs.append(roc_auc_score(yte_b, sign * pte))
    pc = np.array([cal[s] for s in subj])
    mc = regression_metrics(yy, pc)
    print(f"{label:30s} rho={m['spearman']:+.3f} r={m['pearson']:+.3f} mae={m['mae']:.2f} "
          f"mse={m['rmse']**2:.1f} | cal mae={mc['mae']:.2f} mse={mc['rmse']**2:.1f} "
          f"| bacc={np.mean(baccs):.3f} bacc_cal={np.mean(baccs_cal):.3f} auc={np.mean(aucs):.3f}", flush=True)
    return m


def ensemble(y, folds, sources, keys, label):
    """Average z-scored predictions; scaling uses training-inner statistics only."""
    outer, inner_by_fold = {}, []
    for kk, (tr, te) in enumerate(folds):
        ztr_list, zte_list = [], []
        for key in keys:
            ptr = np.array([sources[key][1][kk][s] for s in tr])
            mu, sd = ptr.mean(), ptr.std() + 1e-9
            ztr_list.append((ptr - mu) / sd)
            zte_list.append((np.array([sources[key][0][s] for s in te]) - mu) / sd)
        ztr = np.mean(ztr_list, axis=0)
        zte = np.mean(zte_list, axis=0)
        inner_by_fold.append({s: float(ztr[i]) for i, s in enumerate(tr)})
        for s, v in zip(te, zte):
            outer[s] = float(v)
    return evaluate(y, folds, outer, inner_by_fold, label)


def main():
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    y = {s: float(ph.loc[s, "stai_state"]) for s in ph.index}
    folds = folds_for(0)
    store = {}

    for block in ["eo", "ec", "all"]:
        print(f"\n### block {block}", flush=True)
        bp = load_bp(block)
        ssl = {run: load_set(run, 0, block) for run in ["ssl_align", "ssl_mae", "ssl_cl", "ssl_noalign"]}
        sources = {}
        for run, F in ssl.items():
            o, i = ridge_source(F, y, folds, "mean")
            sources[run] = (o, i)
            evaluate(y, folds, o, i, f"{run} mean ridge")
        for model in ["ridge", "pca_ridge", "enet", "pls"]:
            o, i = static_source(bp, y, folds, "mean", model)
            sources[f"bp_{model}"] = (o, i)
            evaluate(y, folds, o, i, f"bp mean {model}")
        o, i = static_source(bp, y, folds, "mean_std", "enet")
        sources["bp_enet_ms"] = (o, i)
        evaluate(y, folds, o, i, "bp mean_std enet")
        o, i = static_source(bp, y, folds, "mean_std", "ridge")
        sources["bp_ridge_ms"] = (o, i)
        evaluate(y, folds, o, i, "bp mean_std ridge")

        ensemble(y, folds, sources, ["ssl_align", "ssl_mae", "ssl_cl", "ssl_noalign"], "ens 4 SSL")
        ensemble(y, folds, sources, ["ssl_align", "ssl_cl", "ssl_noalign"], "ens align+cl+noalign")
        ensemble(y, folds, sources, ["ssl_align", "bp_pca_ridge"], "ens align+bp_pca")
        ensemble(y, folds, sources, ["ssl_align", "bp_enet_ms"], "ens align+bp_enet_ms")
        ensemble(y, folds, sources, ["ssl_align", "bp_pca_ridge", "bp_enet_ms"], "ens align+bp_pca+bp_enet_ms")

        bp_by_fold = {k: bp for k in range(5)}
        o, i = combine_source([ssl["ssl_align"], bp_by_fold], y, folds, "mean", "ridge")
        evaluate(y, folds, o, i, "concat SSL+BP ridge")
        o, i = combine_source([ssl["ssl_align"], bp_by_fold], y, folds, "mean", "pls")
        evaluate(y, folds, o, i, "concat SSL+BP pls")
        o, i = combine_source([ssl["ssl_noalign"], bp_by_fold], y, folds, "mean", "ridge")
        evaluate(y, folds, o, i, "concat noalign+BP ridge")

        store[block] = sources

    np.savez_compressed(
        ROOT / "results" / "tune_sources.npz",
        **{f"{b}__{k}__out": np.array([store[b][k][0][s] for s in sorted(y)])
           for b in store for k in store[b]},
    )


if __name__ == "__main__":
    main()
