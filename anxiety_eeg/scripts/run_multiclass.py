"""Cross-subject *multi-class* prediction of state anxiety (STAI-S).

This is the main downstream analysis after the project pivoted from continuous
regression to ordinal classification.  Each subject's STAI-S score is binned
into three ordered levels (low / mid / high) using cut-points estimated **only
on the training subjects of each outer fold** (the 33rd and 67th percentiles of
the training STAI-S distribution).  Test-fold labels are never used to define
the cut-points.

Features are the FOOOF-style aperiodic descriptors (32-D 1/f slope + 5x32-D
background-removed residual band power = 192-D), averaged per subject.  The
classifier is an ordered logistic regression (cumulative logit) on the top PCA
components; the number of components is selected by grouped inner CV on the
training subjects only.  The ordinal model exploits the low<mid<high ordering,
which performed better than a nominal multinomial logistic in pilot runs.

Outputs (``results/multiclass/``):
  summary.json                 aggregate metrics across fold seeds
  metrics_seed{k}.json         per-seed metrics + permutation + bootstrap
  predictions_seed{k}.csv      per-subject out-of-fold class probabilities
  confusion_seed{k}.csv        confusion matrix (rows true, cols predicted)
  model_comparison.csv         alternative features / models, seed-0 style
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import exp_improve as E  # noqa: E402
from anxiety_eeg.metrics import (  # noqa: E402
    multiclass_bootstrap_ci,
    multiclass_metrics,
    multiclass_permutation,
)

warnings.filterwarnings("ignore")

OUT = ROOT / "results" / "multiclass"
OUT.mkdir(parents=True, exist_ok=True)

N_CLASSES = 3
LEVEL_NAMES = ["低 (low)", "中 (mid)", "高 (high)"]
# Percentile cut-points for the three levels, estimated on training subjects.
CUT_PCTS = (100.0 / 3.0, 200.0 / 3.0)


# --------------------------------------------------------------------------- #
# Data / features
# --------------------------------------------------------------------------- #
def load_labels() -> dict[str, float]:
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    return {s: float(ph.loc[s, "stai_state"]) for s in ph.index}


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files if k != "feature_names"}


def load_aperiodic(block: str = "eo", corrected: bool = False) -> dict[str, np.ndarray]:
    suffix = "_corrected" if corrected else ""
    path = ROOT / f"data/processed/aperiodic_w4_s2_{block}{suffix}.npz"
    if not path.exists():
        raise SystemExit(f"missing feature cache {path}; run the aperiodic extraction first")
    return _load_npz(path)


def load_bandpower(block: str = "eo") -> dict[str, np.ndarray]:
    return _load_npz(ROOT / f"data/processed/bandpower_w4_s2_{block}.npz")


def subject_matrix(feats: dict[str, np.ndarray], subjects: list[str], agg: str = "mean") -> np.ndarray:
    if agg == "mean":
        return np.stack([feats[s].mean(0) for s in subjects])
    if agg == "mean_std":
        return np.stack([np.concatenate([feats[s].mean(0), feats[s].std(0)]) for s in subjects])
    raise ValueError(agg)


# --------------------------------------------------------------------------- #
# Ordinal (cumulative-logit) model
# --------------------------------------------------------------------------- #
def _ordinal_proba(Xtr, ytr, Xte, maxiter: int = 400) -> np.ndarray:
    """Fit an ordered logistic regression and return P(class) for ``Xte``."""
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    ytr = np.asarray(ytr, int)
    if len(np.unique(ytr)) < 2:
        # Degenerate fold: fall back to the training class frequencies.
        freq = np.bincount(ytr, minlength=N_CLASSES).astype(float)
        return np.tile(freq / freq.sum(), (len(Xte), 1))
    try:
        m = OrderedModel(ytr, Xtr, distr="logit").fit(
            method="bfgs", maxiter=maxiter, disp=False
        )
        proba = np.asarray(m.predict(Xte), float)
    except Exception:  # noqa: BLE001 — hessian failures on tiny folds
        proba = None
    if proba is None or proba.ndim != 2 or proba.shape[1] != N_CLASSES:
        freq = np.bincount(ytr, minlength=N_CLASSES).astype(float)
        proba = np.tile(freq / freq.sum(), (len(Xte), 1))
    return proba


def _select_ncomp(Xtr: np.ndarray, ytr: np.ndarray, grid: tuple[int, ...]) -> int:
    """Choose the PCA dimensionality by grouped inner-CV macro-AUC.

    A multinomial logistic is used as a fast *proxy* for the ordinal model
    inside the inner loop (the ordinal fit is ~40x slower and the ranking of
    ``ncomp`` is nearly identical); the outer evaluation always uses the
    ordinal model.
    """
    n_splits = min(4, len(np.unique(ytr)), len(ytr) // 2)
    if n_splits < 2:
        return grid[len(grid) // 2]
    gkf = GroupKFold(n_splits=n_splits)
    best, best_score = grid[len(grid) // 2], -np.inf
    for n in grid:
        vals = []
        for itr, iva in gkf.split(Xtr, ytr, np.arange(len(Xtr))):
            if len(np.unique(ytr[itr])) < 2 or len(np.unique(ytr[iva])) < 2:
                continue
            sc = StandardScaler().fit(Xtr[itr])
            pca = PCA(n_components=min(n, len(itr) - 1)).fit(sc.transform(Xtr[itr]))
            proba = _nominal_proba(pca.transform(sc.transform(Xtr[itr])), ytr[itr],
                                   pca.transform(sc.transform(Xtr[iva])))
            vals.append(multiclass_metrics(ytr[iva], proba, n_classes=N_CLASSES)["macro_auc"])
        score = float(np.nanmean(vals)) if vals else -np.inf
        if score > best_score:
            best, best_score = n, score
    return best


def ordinal_cv(
    X: np.ndarray,
    y: dict[str, float],
    subjects: list[str],
    folds: list[tuple[list[str], list[str]]],
    ncomp_grid: tuple[int, ...] = (4, 6, 8, 12, 16),
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Out-of-fold class probabilities and ordinal labels for all subjects."""
    sidx = {s: i for i, s in enumerate(subjects)}
    proba = np.zeros((len(subjects), N_CLASSES))
    labels = np.full(len(subjects), -1, int)
    chosen: list[int] = []
    for tr, te in folds:
        ytr = np.array([y[s] for s in tr])
        cuts = np.percentile(ytr, CUT_PCTS)
        ltr = np.digitize(ytr, cuts)
        lte = np.digitize(np.array([y[s] for s in te]), cuts)
        tri = [sidx[s] for s in tr]
        tei = [sidx[s] for s in te]
        sc = StandardScaler().fit(X[tri])
        Xtr_s = sc.transform(X[tri])
        n = _select_ncomp(Xtr_s, ltr, ncomp_grid)
        chosen.append(n)
        pca = PCA(n_components=min(n, len(tr) - 1)).fit(Xtr_s)
        proba[tei] = _ordinal_proba(pca.transform(Xtr_s), ltr, pca.transform(sc.transform(X[tei])))
        labels[tei] = lte
    return proba, labels, chosen


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def evaluate(proba: np.ndarray, labels: np.ndarray, subjects: list[str], seed: int) -> dict:
    m = multiclass_metrics(labels, proba, n_classes=N_CLASSES)
    ci = {
        key: multiclass_bootstrap_ci(labels, proba, key, n_boot=1000, seed=seed)
        for key in ("macro_auc", "balanced_accuracy", "accuracy")
    }
    perm = multiclass_permutation(labels, proba, "macro_auc", n_perm=5000, seed=seed)
    pred = proba.argmax(1)
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(labels, pred, labels=list(range(N_CLASSES))).tolist()
    return {
        "seed": seed,
        **m,
        "macro_auc_ci": list(ci["macro_auc"]),
        "balanced_accuracy_ci": list(ci["balanced_accuracy"]),
        "accuracy_ci": list(ci["accuracy"]),
        "permutation": perm,
        "confusion": cm,
        "pred_counts": np.bincount(pred, minlength=N_CLASSES).tolist(),
    }


def run_seed(y: dict[str, float], subjects: list[str], X: np.ndarray, seed: int) -> dict:
    folds = E.folds_for(seed)
    proba, labels, chosen = ordinal_cv(X, y, subjects, folds)
    res = evaluate(proba, labels, subjects, seed)
    res["ncomp_per_fold"] = chosen
    # Save per-subject predictions.
    pred = proba.argmax(1)
    pd.DataFrame(
        {
            "subject": subjects,
            "stai_state": [y[s] for s in subjects],
            "true_level": labels,
            "pred_level": pred,
            **{f"p_level{k}": proba[:, k] for k in range(N_CLASSES)},
        }
    ).to_csv(OUT / f"predictions_seed{seed}.csv", index=False)
    pd.DataFrame(
        res["confusion"], index=LEVEL_NAMES, columns=LEVEL_NAMES
    ).to_csv(OUT / f"confusion_seed{seed}.csv")
    with open(OUT / f"metrics_seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)
    return res


# --------------------------------------------------------------------------- #
# Model / feature comparison (sanity + honesty)
# --------------------------------------------------------------------------- #
def _nominal_proba(Xtr, ytr, Xte) -> np.ndarray:
    m = LogisticRegression(C=0.03, max_iter=5000, class_weight="balanced")
    m.fit(Xtr, ytr)
    proba = np.zeros((len(Xte), N_CLASSES))
    for j, cls in enumerate(m.classes_):
        proba[:, cls] = m.predict_proba(Xte)[:, j]
    return proba


def _nominal_cv(X, y, subjects, folds, ncomp=6) -> tuple[np.ndarray, np.ndarray]:
    sidx = {s: i for i, s in enumerate(subjects)}
    proba = np.zeros((len(subjects), N_CLASSES))
    labels = np.full(len(subjects), -1, int)
    for tr, te in folds:
        ytr = np.array([y[s] for s in tr])
        cuts = np.percentile(ytr, CUT_PCTS)
        ltr, lte = np.digitize(ytr, cuts), np.digitize(np.array([y[s] for s in te]), cuts)
        tri, tei = [sidx[s] for s in tr], [sidx[s] for s in te]
        sc = StandardScaler().fit(X[tri])
        pca = PCA(n_components=min(ncomp, len(tr) - 1)).fit(sc.transform(X[tri]))
        proba[tei] = _nominal_proba(pca.transform(sc.transform(X[tri])), ltr,
                                    pca.transform(sc.transform(X[tei])))
        labels[tei] = lte
    return proba, labels


def comparison(y: dict[str, float], subjects: list[str]) -> pd.DataFrame:
    """Compare features and models on fold seed 0 (single fixed split)."""
    folds = E.folds_for(0)
    rows = []
    feats = {
        "aperiodic (192D)": subject_matrix(load_aperiodic("eo"), subjects),
        "bandpower (~500D)": subject_matrix(load_bandpower("eo"), subjects),
    }
    for name, X in feats.items():
        proba, labels, _ = ordinal_cv(X, y, subjects, folds)
        m = multiclass_metrics(labels, proba, n_classes=N_CLASSES)
        rows.append({"feature": name, "model": "ordered logit", **m})
        proba_n, labels_n = _nominal_cv(X, y, subjects, folds)
        m_n = multiclass_metrics(labels_n, proba_n, n_classes=N_CLASSES)
        rows.append({"feature": name, "model": "multinomial logit", **m_n})
    # SSL encoder features (fold-specific encoding, seed 0)
    for run in ("ssl_noalign", "ssl_align"):
        F = E.load_set(run, 0, "eo")
        X = np.stack([F[0][s].mean(0) for s in subjects])
        proba, labels, _ = ordinal_cv(X, y, subjects, folds)
        m = multiclass_metrics(labels, proba, n_classes=N_CLASSES)
        rows.append({"feature": f"{run} (128D)", "model": "ordered logit", **m})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "model_comparison.csv", index=False)
    return df


def main() -> int:
    y = load_labels()
    subjects = sorted(y)
    X = subject_matrix(load_aperiodic("eo"), subjects)

    seeds = range(5)
    results = []
    for seed in seeds:
        res = run_seed(y, subjects, X, seed)
        results.append(res)
        print(
            f"seed{seed} macroAUC={res['macro_auc']:.3f} bacc={res['balanced_accuracy']:.3f} "
            f"acc={res['accuracy']:.3f} kappa={res['cohen_kappa']:.3f} "
            f"ordMAE={res['ordinal_mae']:.3f} p={res['permutation']['p_value']:.4f} "
            f"ncomp={res['ncomp_per_fold']}",
            flush=True,
        )

    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))}
                       for r in results])
    summary = {
        "n_subjects": len(subjects),
        "n_classes": N_CLASSES,
        "level_names": LEVEL_NAMES,
        "cut_percentiles": list(CUT_PCTS),
        "feature": "aperiodic (32 slope + 160 residual band power = 192D), subject mean",
        "model": "ordered logistic regression on PCA components (ncomp by inner grouped CV)",
        "fold_seeds": list(seeds),
        "macro_auc_mean": float(df["macro_auc"].mean()),
        "macro_auc_sd": float(df["macro_auc"].std()),
        "balanced_accuracy_mean": float(df["balanced_accuracy"].mean()),
        "balanced_accuracy_sd": float(df["balanced_accuracy"].std()),
        "accuracy_mean": float(df["accuracy"].mean()),
        "accuracy_sd": float(df["accuracy"].std()),
        "cohen_kappa_mean": float(df["cohen_kappa"].mean()),
        "cohen_kappa_sd": float(df["cohen_kappa"].std()),
        "ordinal_mae_mean": float(df["ordinal_mae"].mean()),
        "ordinal_mae_sd": float(df["ordinal_mae"].std()),
        "perm_p_max": float(max(r["permutation"]["p_value"] for r in results)),
        "per_seed": [{k: v for k, v in r.items()} for r in results],
    }
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)

    print("\n== model / feature comparison (fold seed 0) ==", flush=True)
    cmp = comparison(y, subjects)
    print(cmp[["feature", "model", "macro_auc", "balanced_accuracy", "accuracy"]]
          .to_string(index=False), flush=True)

    print(f"\nMEAN macroAUC={summary['macro_auc_mean']:.3f}±{summary['macro_auc_sd']:.3f} "
          f"bacc={summary['balanced_accuracy_mean']:.3f}±{summary['balanced_accuracy_sd']:.3f} "
          f"acc={summary['accuracy_mean']:.3f} kappa={summary['cohen_kappa_mean']:.3f} "
          f"ordMAE={summary['ordinal_mae_mean']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
