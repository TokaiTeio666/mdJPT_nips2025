"""Evaluation metrics and resampling-based inference."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    if len(y) < 3:
        return {k: float("nan") for k in ("pearson", "spearman", "mae", "rmse", "r2")}
    return {
        "pearson": float(stats.pearsonr(y, p)[0]),
        "spearman": float(stats.spearmanr(y, p)[0]),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)),
    }


def classification_metrics(
    y: np.ndarray, p: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    pred = (p >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    out["specificity"] = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    else:
        out["auc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def multiclass_metrics(
    y: np.ndarray,
    proba: np.ndarray,
    n_classes: int = 3,
    labels: list[int] | None = None,
) -> dict[str, float]:
    """Metrics for nominal/ordinal multi-class prediction from class probabilities.

    ``proba`` is ``[N, n_classes]``.  The reported ``macro_auc`` is the mean
    one-vs-rest ROC AUC over classes present in ``y``.  ``ordinal_mae`` treats
    the class index as a rank, so it is meaningful only when the classes are
    ordered (low < mid < high).
    """
    y = np.asarray(y, int)
    proba = np.asarray(proba, float)
    labels = labels or list(range(n_classes))
    pred = np.asarray(labels)[proba.argmax(1)]
    present = sorted(np.unique(y))
    out: dict[str, float] = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "cohen_kappa": float(cohen_kappa_score(y, pred)),
        "ordinal_mae": float(np.mean(np.abs(y - pred))),
    }
    # Macro F1 over the full label set (zero for absent predicted classes).
    out["macro_f1"] = float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))
    Y = label_binarize(y, classes=labels)
    if Y.shape[1] == 1:
        Y = np.hstack([1 - Y, Y])
    aucs = []
    for k in present:
        if len(np.unique(Y[:, k])) > 1:
            aucs.append(roc_auc_score(Y[:, k], proba[:, k]))
    out["macro_auc"] = float(np.mean(aucs)) if aucs else float("nan")
    return out


def _fast_macro_auc(y: np.ndarray, proba: np.ndarray, labels: list[int]) -> float:
    """Rank-based macro one-vs-rest AUC (avoids per-call sklearn overhead)."""
    y = np.asarray(y, int)
    aucs = []
    for k, cls in enumerate(labels):
        pos = y == cls
        m = int(pos.sum())
        n = len(y) - m
        if m == 0 or n == 0:
            continue
        ranks = stats.rankdata(proba[:, k])
        auc = (ranks[pos].sum() - m * (m + 1) / 2.0) / (m * n)
        aucs.append(auc)
    return float(np.mean(aucs)) if aucs else float("nan")


def multiclass_permutation(
    y: np.ndarray,
    proba: np.ndarray,
    metric: str = "macro_auc",
    n_perm: int = 5000,
    seed: int = 0,
    n_classes: int = 3,
) -> dict[str, float]:
    """Two-sided label-permutation test on fixed out-of-fold probabilities.

    Only the requested metric is evaluated per permutation (the AUC path is
    vectorised) so 5000 permutations run in a few seconds.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    labels = list(range(n_classes))

    def score(yy):
        if metric == "macro_auc":
            return _fast_macro_auc(yy, proba, labels)
        return multiclass_metrics(yy, proba, n_classes=n_classes)[metric]

    observed = score(y)
    if not np.isfinite(observed):
        return {"observed": float("nan"), "p_value": float("nan"),
                "null_mean": float("nan"), "null_sd": float("nan")}
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = score(rng.permutation(y))
    null = null[np.isfinite(null)]
    center = float(null.mean())
    dev = abs(observed - center)
    pval = (1 + np.sum(np.abs(null - center) >= dev)) / (1 + len(null))
    return {
        "observed": float(observed),
        "p_value": float(pval),
        "null_mean": center,
        "null_sd": float(null.std()),
    }


def multiclass_bootstrap_ci(
    y: np.ndarray,
    proba: np.ndarray,
    metric: str = "macro_auc",
    n_boot: int = 2000,
    seed: int = 0,
    n_classes: int = 3,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI over subjects for a multi-class metric."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    proba = np.asarray(proba, float)
    n = len(y)
    labels = list(range(n_classes))

    def score(yy, pp):
        if metric == "macro_auc":
            return _fast_macro_auc(yy, pp, labels)
        return multiclass_metrics(yy, pp, n_classes=n_classes)[metric]

    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        try:
            v = score(y[idx], proba[idx])
        except Exception:  # noqa: BLE001
            continue
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 10:
        return float("nan"), float("nan"), float("nan")
    est = score(y, proba)
    return float(est), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _single_metric(y: np.ndarray, p: np.ndarray, kind: str, metric: str) -> float:
    """Cheap single-metric evaluation used inside bootstrap/permutation loops."""
    if kind == "regression":
        if metric == "spearman":
            return float(stats.spearmanr(y, p)[0])
        if metric == "pearson":
            return float(stats.pearsonr(y, p)[0])
        if metric == "mae":
            return float(mean_absolute_error(y, p))
        if metric == "rmse":
            return float(np.sqrt(mean_squared_error(y, p)))
        if metric == "r2":
            return float(r2_score(y, p))
        return float(regression_metrics(y, p)[metric])
    if metric == "auc":
        return float(roc_auc_score(y, p))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y, (p >= 0.5).astype(int)))
    if metric == "f1":
        return float(f1_score(y, (p >= 0.5).astype(int), zero_division=0))
    return float(classification_metrics(y, p)[metric])


def bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    kind: str = "regression",
    metric: str = "spearman",
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI, resampling subjects."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy, pp = y[idx], p[idx]
        if kind == "classification" and len(np.unique(yy)) < 2:
            continue
        try:
            vals.append(_single_metric(yy, pp, kind, metric))
        except Exception:  # noqa: BLE001
            continue
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    if len(vals) < 10:
        return float("nan"), float("nan"), float("nan")
    est = (
        regression_metrics(y, p)[metric]
        if kind == "regression"
        else classification_metrics(y, p)[metric]
    )
    return float(est), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def permutation_test(
    y: np.ndarray,
    p: np.ndarray,
    kind: str = "regression",
    metric: str = "spearman",
    n_perm: int = 10000,
    seed: int = 0,
    alternative: str = "two-sided",
) -> dict[str, float]:
    """Permutation test on out-of-fold predictions (subject level).

    By default a two-sided test is used, so a model that predicts in the
    opposite direction (e.g. a sign error) is not reported as p ~ 1.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    p = np.asarray(p, float)

    def score(yy, pp):
        return _single_metric(yy, pp, kind, metric)

    observed = score(y, p)
    if not np.isfinite(observed):
        return {"observed": float("nan"), "p_value": float("nan"),
                "null_mean": float("nan"), "null_sd": float("nan")}
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = score(rng.permutation(y), p)
    null = null[np.isfinite(null)]
    if len(null) == 0:
        return {"observed": float(observed), "p_value": float("nan"),
                "null_mean": float("nan"), "null_sd": float("nan")}
    if alternative == "two-sided":
        center = float(null.mean())
        dev = abs(observed - center)
        pval = (1 + np.sum(np.abs(null - center) >= dev)) / (1 + len(null))
    elif metric in ("mae", "rmse"):
        pval = (1 + np.sum(null <= observed)) / (1 + len(null))
    else:
        pval = (1 + np.sum(null >= observed)) / (1 + len(null))
    return {
        "observed": float(observed),
        "p_value": float(pval),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std()),
    }


def delong_auc(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> tuple[float, float]:
    """DeLong test for two correlated ROC AUCs (fast implementation)."""
    y = np.asarray(y, int)
    from scipy.stats import norm

    def midrank(x):
        return stats.rankdata(x, method="average")

    def compute_placement(p):
        pos = p[y == 1]
        neg = p[y == 0]
        m, n = len(pos), len(neg)
        tx = midrank(pos)
        ty = midrank(neg)
        tz = midrank(np.concatenate([pos, neg]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        v01 = (tz[:m] - tx) / n
        v10 = 1.0 - (tz[m:] - ty) / m
        return auc, v01, v10

    auc1, v1, w1 = compute_placement(p1)
    auc2, v2, w2 = compute_placement(p2)
    s = np.var(v1) / len(v1) + np.var(w1) / len(w1) + np.var(v2) / len(v2) + np.var(w2) / len(w2)
    cov = np.cov(v1, v2)[0, 1] / len(v1) + np.cov(w1, w2)[0, 1] / len(w1)
    se = np.sqrt(max(s - 2 * cov, 1e-12))
    z = (auc1 - auc2) / se
    return float(z), float(2 * (1 - norm.cdf(abs(z))))
