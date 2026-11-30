"""Compare final candidate pipelines with raw (uncalibrated) probes."""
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
import probe_oof as P  # noqa: E402
from anxiety_eeg.metrics import regression_metrics  # noqa: E402


def evaluate(y, folds, outer, inner):
    subj = sorted(y)
    yy = np.array([y[s] for s in subj])
    pp = np.array([outer[s] for s in subj])
    reg = regression_metrics(yy, pp)
    baccs, accs, aucs = [], [], []
    for k, (tr, te) in enumerate(folds):
        ptr = np.array([inner[k][s] for s in tr])
        thr = float(np.median(ptr))
        ytr_med = float(np.median([y[s] for s in tr]))
        yte_b = np.array([int(y[s] >= ytr_med) for s in te])
        pte = np.array([outer[s] for s in te])
        baccs.append(balanced_accuracy_score(yte_b, (pte >= thr).astype(int)))
        accs.append(float(np.mean((pte >= thr).astype(int) == yte_b)))
        if len(np.unique(yte_b)) > 1:
            sign = 1.0 if stats.spearmanr(np.array([y[s] for s in tr]), ptr)[0] >= 0 else -1.0
            aucs.append(roc_auc_score(yte_b, sign * pte))
    return reg, dict(bacc=np.mean(baccs), acc=np.mean(accs), auc=np.mean(aucs))


def z_combine(outer_list, inner_list, y, folds):
    outer, inner = {}, []
    for k, (tr, te) in enumerate(folds):
        ztrs, ztes = [], []
        for o, inn in zip(outer_list, inner_list):
            ptr = np.array([inn[k][s] for s in tr])
            mu, sd = ptr.mean(), ptr.std() + 1e-9
            ztrs.append((ptr - mu) / sd)
            ztes.append((np.array([o[s] for s in te]) - mu) / sd)
        inner.append({s: float(np.mean([z[i] for z in ztrs])) for i, s in enumerate(tr)})
        for s, v in zip(te, np.mean(ztes, 0)):
            outer[s] = float(v)
    return outer, inner


def show(tag, y, folds, outer, inner):
    reg, cls = evaluate(y, folds, outer, inner)
    print(f"{tag:40s} rho={reg['spearman']:+.3f} r={reg['pearson']:+.3f} mae={reg['mae']:.2f} "
          f"mse={reg['rmse']**2:.1f} r2={reg['r2']:+.3f} | bacc={cls['bacc']:.3f} "
          f"acc={cls['acc']:.3f} auc={cls['auc']:.3f}", flush=True)
    return reg, cls


def main():
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    y = {s: float(ph.loc[s, "stai_state"]) for s in ph.index}
    out = {}
    for seed in [0, 1]:
        print(f"===== fold seed {seed} =====")
        folds = E.folds_for(seed)
        runs = ["ssl_align"] if seed == 1 else ["ssl_align", "ssl_noalign"]
        cache = {}
        for run in runs:
            for block in ["eo", "ec", "all"]:
                cache[(run, block)] = P.probe(E.load_set(run, seed, block), y, folds)
        if seed == 0:
            for run in ["ssl_mae", "ssl_cl"]:
                for block in ["eo", "ec"]:
                    cache[(run, block)] = P.probe(E.load_set(run, seed, block), y, folds)
        for run in runs:
            for block in ["eo", "ec", "all"]:
                o, i = cache[(run, block)]
                out[(seed, run, block)] = show(f"{run} {block}", y, folds, o, i)
        # EO+EC average
        o, i = z_combine([cache[(runs[0], "eo")][0], cache[(runs[0], "ec")][0]],
                         [cache[(runs[0], "eo")][1], cache[(runs[0], "ec")][1]], y, folds)
        out[(seed, runs[0], "eo+ec")] = show(f"{runs[0]} eo+ec", y, folds, o, i)
        if seed == 0:
            for keys, tag in [(["ssl_align", "ssl_noalign"], "align+noalign EO"),
                              (["ssl_align", "ssl_mae", "ssl_cl", "ssl_noalign"], "4-objective ensemble EO")]:
                o, i = z_combine([cache[(k, "eo")][0] for k in keys],
                                 [cache[(k, "eo")][1] for k in keys], y, folds)
                out[(seed, tag)] = show(tag, y, folds, o, i)

    with open(ROOT / "results" / "compare_final.json", "w", encoding="utf-8") as f:
        json.dump({str(k): {"regression": v[0], "classification": v[1]} for k, v in out.items()},
                  f, ensure_ascii=False, indent=2, default=float)


if __name__ == "__main__":
    main()
