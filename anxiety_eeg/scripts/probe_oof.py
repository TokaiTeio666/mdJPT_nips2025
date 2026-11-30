"""Exact reproduction of the original Ridge probe + inner OOF predictions.

Alpha selection follows ``downstream._select_alpha`` exactly (5 inner grouped
folds, alphas 0.1..1000), so seed-0 predictions match the frozen results.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import exp_improve as E  # noqa: E402

ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]


def _alpha(Xtr, ytr):
    gkf = GroupKFold(n_splits=min(5, len(ytr)))
    best, best_score, parts = ALPHAS[0], -np.inf, {}
    for a in ALPHAS:
        scores, pp = [], []
        for itr, iva in gkf.split(Xtr, ytr, np.arange(len(ytr))):
            sc = StandardScaler().fit(Xtr[itr])
            p = Ridge(alpha=a).fit(sc.transform(Xtr[itr]), ytr[itr]).predict(sc.transform(Xtr[iva]))
            scores.append(stats.spearmanr(ytr[iva], p)[0])
            pp.append((iva, p))
        s = float(np.nanmean(scores))
        parts[a] = pp
        if s > best_score:
            best, best_score = a, s
    return best, parts[best]


def probe(F_by_fold, y, folds, kind="mean"):
    """Return outer predictions and per-fold inner OOF predictions."""
    outer, inner = {}, []
    for k, (tr, te) in enumerate(folds):
        Xtr, Xte = E.mat(F_by_fold[k], tr, kind), E.mat(F_by_fold[k], te, kind)
        ytr = np.array([y[s] for s in tr])
        a, parts = _alpha(Xtr, ytr)
        d = {}
        for iva, p in parts:
            for i, v in zip(iva, p):
                d[tr[i]] = float(v)
        inner.append(d)
        sc = StandardScaler().fit(Xtr)
        p = Ridge(alpha=a).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
        for s, v in zip(te, p):
            outer[s] = float(v)
    return outer, inner


def combine(outer_list, inner_list, y, folds):
    """Z-score each source with training-inner statistics, average, then
    calibrate the ensemble on inner OOF predictions."""
    cal = {}
    for k, (tr, te) in enumerate(folds):
        ztrs, ztes = [], []
        for o, inn in zip(outer_list, inner_list):
            ptr = np.array([inn[k][s] for s in tr])
            mu, sd = ptr.mean(), ptr.std() + 1e-9
            ztrs.append((ptr - mu) / sd)
            ztes.append((np.array([o[s] for s in te]) - mu) / sd)
        ztr, zte = np.mean(ztrs, 0), np.mean(ztes, 0)
        b, a = np.polyfit(ztr, np.array([y[s] for s in tr]), 1)
        for s, v in zip(tr, a + b * ztr):
            cal[s] = float(v)
        for s, v in zip(te, a + b * zte):
            cal[s] = float(v)
    return cal


def score_cal(y, folds, cal):
    baccs, accs, aucs = [], [], []
    for k, (tr, te) in enumerate(folds):
        thr = float(np.median([y[s] for s in tr]))
        yte_b = np.array([int(y[s] >= thr) for s in te])
        pt = np.array([cal[s] for s in te])
        baccs.append(balanced_accuracy_score(yte_b, (pt >= thr).astype(int)))
        accs.append(float(np.mean((pt >= thr).astype(int) == yte_b)))
        if len(np.unique(yte_b)) > 1:
            sign = 1.0 if stats.spearmanr(np.array([y[s] for s in tr]),
                                          np.array([cal[s] for s in tr]))[0] >= 0 else -1.0
            aucs.append(roc_auc_score(yte_b, sign * pt))
    return dict(bacc=float(np.mean(baccs)), acc=float(np.mean(accs)), auc=float(np.mean(aucs)))


def regression_cal(y, cal):
    from anxiety_eeg.metrics import regression_metrics
    subj = sorted(y)
    return regression_metrics(np.array([y[s] for s in subj]), np.array([cal[s] for s in subj]))
