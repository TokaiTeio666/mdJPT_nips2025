"""Cross-subject downstream evaluation (regression and classification)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anxiety_eeg.data import load_all_processed  # noqa: E402
from anxiety_eeg.downstream import (  # noqa: E402
    encode,
    finetune_deep,
    pls_subject,
    ridge_subject,
    ridge_window,
    svr_subject,
)
from anxiety_eeg.features import bandpower_features  # noqa: E402
from anxiety_eeg.metrics import (  # noqa: E402
    bootstrap_ci,
    classification_metrics,
    permutation_test,
    regression_metrics,
)
from anxiety_eeg.models import PatchTransformerEncoder  # noqa: E402
from anxiety_eeg.ssl import load_encoder  # noqa: E402
from anxiety_eeg.windows import (  # noqa: E402
    binary_labels,
    build_window_cache,
    inner_split,
    make_folds,
    normalise,
    subject_stats,
)

ALL_VARIANTS = [
    "demo",
    "bp_subject",
    "bp_window",
    "bp_paper",
    "bp_pls",
    "bp_paper_pls",
    "bp_svr",
    "ssl_linear_subject",
    "ssl_linear_window",
    "scratch_linear_subject",
    "scratch_linear_window",
    "scratch_finetune",
    "ssl_finetune",
]

PAPER_CHANNELS = {"Fz", "Pz", "F3", "F4", "F7", "F8"}


def get_folds(cache, cfg, seed):
    path = ROOT / "runs" / "folds" / f"seed{seed}.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return [(v["train"], v["test"]) for _, v in sorted(d.items(), key=lambda kv: int(kv[0]))]
    labels = binary_labels(cache, target="trait", rule="median")
    folds = make_folds(cache.subjects, labels, cfg["folds"]["n_splits"], seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({str(i): {"train": tr, "test": te} for i, (tr, te) in enumerate(folds)}, indent=2),
        encoding="utf-8",
    )
    return folds


def bandpower_all(cache, win_sec, stride_sec, block="all"):
    path = ROOT / "data" / "processed" / f"bandpower_w{win_sec:g}_s{stride_sec:g}_{block}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files if k != "feature_names"}, list(z["feature_names"])
    feats, names = {}, None
    for s in cache.subjects:
        X, names = bandpower_features(cache.x[s], cache.sfreq, cache.ch_names)
        feats[s] = X
    np.savez_compressed(path, feature_names=np.asarray(names), **feats)
    return feats, names


def demo_features(cache):
    sex = np.array([1.0 if cache.sex[s].upper().startswith("M") else 0.0 for s in cache.subjects])
    age = np.array([cache.age[s] for s in cache.subjects], float)
    return {s: np.array([[age[i], sex[i]]], np.float32) for i, s in enumerate(cache.subjects)}


def _demo_predict(cache, y, train_subjects, test_subjects, task):
    feats = demo_features(cache)
    Ztr = np.stack([feats[s][0] for s in train_subjects])
    Zte = np.stack([feats[s][0] for s in test_subjects])
    ytr = np.array([y[s] for s in train_subjects], float)
    sc = StandardScaler().fit(Ztr)
    Ztr, Zte = sc.transform(Ztr), sc.transform(Zte)
    if task == "regression":
        return Ridge(alpha=10.0).fit(Ztr, ytr).predict(Zte)
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000).fit(Ztr, ytr.astype(int))
    return m.predict_proba(Zte)[:, 1]


def evaluate(y_true, y_pred, task, folds=None):
    if task == "regression":
        m = regression_metrics(y_true, y_pred)
        est, lo, hi = bootstrap_ci(y_true, y_pred, "regression", "spearman", seed=0)
        m["spearman_ci"] = [est, lo, hi]
        m["permutation"] = permutation_test(y_true, y_pred, "regression", "spearman", n_perm=5000)
        return m

    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    m = classification_metrics(y_true, y_pred)
    est, lo, hi = bootstrap_ci(y_true, y_pred, "classification", "auc", n_boot=1000, seed=0)
    m["auc_ci"] = [est, lo, hi]
    m["permutation"] = permutation_test(y_true, y_pred, "classification", "auc", n_perm=2000)

    if folds is not None:
        # With fold-specific median thresholds, pooled AUC mixes cut-points.
        # Report the mean of within-fold AUCs and permute labels within folds.
        aucs, baccs = [], []
        for f in np.unique(folds):
            mask = folds == f
            if len(np.unique(y_true[mask])) < 2:
                continue
            aucs.append(float(roc_auc_score(y_true[mask], y_pred[mask])))
            baccs.append(float(balanced_accuracy_score(y_true[mask], (y_pred[mask] >= 0.5).astype(int))))
        m["auc_fold_mean"] = float(np.mean(aucs)) if aucs else float("nan")
        m["auc_fold_sd"] = float(np.std(aucs)) if aucs else float("nan")
        m["balanced_accuracy_fold_mean"] = float(np.mean(baccs)) if baccs else float("nan")

        rng = np.random.default_rng(0)
        obs = float(roc_auc_score(y_true, y_pred))
        null = np.empty(2000)
        for i in range(2000):
            yp = y_true.copy()
            for f in np.unique(folds):
                idx = np.where(folds == f)[0]
                yp[idx] = rng.permutation(yp[idx])
            null[i] = roc_auc_score(yp, y_pred)
        center = float(null.mean())
        m["permutation_within_fold"] = {
            "observed": obs,
            "p_value": float((1 + np.sum(np.abs(null - center) >= abs(obs - center))) / (1 + len(null))),
            "null_mean": center,
            "null_sd": float(null.std()),
        }

        # Fold-aware bootstrap CI for the mean within-fold AUC.
        boot = []
        for _ in range(1000):
            vals = []
            for f in np.unique(folds):
                idx = np.where(folds == f)[0]
                take = rng.choice(idx, size=len(idx), replace=True)
                if len(np.unique(y_true[take])) < 2:
                    continue
                vals.append(roc_auc_score(y_true[take], y_pred[take]))
            if vals:
                boot.append(np.mean(vals))
        if boot:
            m["auc_ci_fold"] = [m["auc_fold_mean"], float(np.percentile(boot, 2.5)),
                                float(np.percentile(boot, 97.5))]

        # Canonical keys: fold-aware metrics; pooled values kept for transparency.
        m["auc_pooled"] = m["auc"]
        m["auc_ci_pooled"] = m["auc_ci"]
        m["permutation_pooled"] = m["permutation"]
        m["auc"] = m["auc_fold_mean"]
        m["auc_ci"] = m.get("auc_ci_fold", m["auc_ci_pooled"])
        m["permutation"] = m["permutation_within_fold"]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--ssl-name", default="ssl_joint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="regression", choices=["regression", "classification"])
    ap.add_argument("--target", default=None, choices=["trait", "state", "bis"])
    ap.add_argument("--block", default="eo", choices=["all", "eo", "ec"])
    ap.add_argument("--variants", default=",".join(ALL_VARIANTS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-folds", type=int, default=None)
    args = ap.parse_args()

    import random

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    processed = load_all_processed(ROOT / data_cfg["processed"])
    cache = build_window_cache(processed, data_cfg["win_sec"], data_cfg["stride_sec"])
    if args.block != "all":
        from anxiety_eeg.windows import subset_by_block

        cache = subset_by_block(cache, 0 if args.block == "eo" else 1)
    stats = subject_stats(processed)
    bp, bp_names = bandpower_all(cache, data_cfg["win_sec"], data_cfg["stride_sec"], args.block)
    # Feature subset analysed by the source paper: Fz/Pz theta & alpha power
    # plus mid-/lateral-frontal alpha asymmetry.
    keep = [
        i
        for i, n in enumerate(bp_names)
        if (n.startswith(("logpow_theta", "logpow_alpha", "logratio_theta_alpha"))
            and n.rsplit("_", 1)[-1] in PAPER_CHANNELS)
        or n.startswith("asym_")
    ]
    bp_paper = {s: bp[s][:, keep] for s in bp}
    folds = get_folds(cache, cfg, args.seed)
    if args.max_folds:
        folds = folds[: args.max_folds]

    target = args.target or (
        cfg["targets"]["classification"] if args.task == "classification" else cfg["targets"]["regression"]
    )
    rule = cfg["targets"].get("class_rule", "median")
    if target == "bis":
        ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv")
        y_raw = dict(zip(ph["participant_id"], ph["bis_total"]))
        raw_score = {s: float(v) for s, v in y_raw.items() if np.isfinite(v)}
        print(f"BIS target: {len(raw_score)} subjects with scores")
    else:
        y_raw = cache.y_trait if target == "trait" else cache.y_state
        raw_score = {s: float(v) for s, v in y_raw.items()}

    if args.task == "regression":
        y = raw_score
    elif rule == "threshold":
        thr = cfg["targets"]["class_threshold"]
        y = {s: int(v >= thr) for s, v in raw_score.items()}
        print(f"a-priori threshold {thr}: {sum(y.values())}/{len(y)} positive")
    else:
        # Median labels are computed inside each fold from training subjects
        # only (see the fold loop), never from the full sample.
        y = {s: int(v >= np.median(list(raw_score.values()))) for s, v in raw_score.items()}
        print("median-split labels will be re-derived per fold from training subjects")

    name = args.out or f"{args.ssl_name}_{args.task}_{target}_{args.block}_seed{args.seed}"
    out_dir = ROOT / "results" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "classification":
        labels_for_split = {s: int(v) for s, v in y.items()}
    else:
        # Inner splits are stratified by a binarised trait score, which is only
        # used to balance the early-stopping set, never to fit the model.
        labels_for_split = binary_labels(cache, target="trait", rule="median")
    ssl_ckpt_dir = ROOT / "runs" / "ssl" / args.ssl_name / f"seed{args.seed}"
    norm = cfg["downstream"]["norm"]

    records = []
    for k, (train_subs, test_subs) in enumerate(folds):
        t0 = time.time()
        train_subs = [s for s in train_subs if s in y]
        test_subs = [s for s in test_subs if s in y]
        if not test_subs:
            continue
        print(f"\n=== fold {k}: {len(train_subs)} train / {len(test_subs)} test ===")
        thr_fold = None
        if args.task == "classification" and rule == "median":
            # Derive the split threshold from training subjects only.
            thr_fold = float(np.median([raw_score[s] for s in train_subs]))
            y_fold = {s: int(raw_score[s] >= thr_fold) for s in train_subs + test_subs}
            labels_fold = {s: y_fold[s] for s in train_subs}
        else:
            y_fold = y
            labels_fold = labels_for_split
        inner_tr, inner_va = inner_split(train_subs, labels_fold, 0.2, seed=args.seed * 100 + k)

        enc = None
        feats_ssl = None
        if any(v.startswith("ssl_") for v in variants):
            ckpt = ssl_ckpt_dir / f"fold{k}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"missing SSL checkpoint {ckpt}; run run_ssl.py first")
            enc, ck = load_encoder(ckpt, device)
            feats_ssl = {}
            for s in cache.subjects:  # encoding test subjects is label-free
                X = normalise(cache.x[s], norm, stats.get(s), cfg["ssl"]["scale"])
                feats_ssl[s] = encode(enc, X, device)

        feats_scratch = None
        if any(v.startswith("scratch_linear") for v in variants):
            torch.manual_seed(args.seed * 1000 + k)
            enc_s = PatchTransformerEncoder(
                n_ch=len(cache.ch_names),
                n_t=cache.x[cache.subjects[0]].shape[1],
                patch=cfg["ssl"]["patch"],
                stride=cfg["ssl"]["stride"],
                d=cfg["ssl"]["d"],
                depth=cfg["ssl"]["depth"],
                heads=cfg["ssl"]["heads"],
                mlp_ratio=cfg["ssl"].get("mlp_ratio", 2.0),
                drop=cfg["ssl"]["dropout"],
            ).to(device)
            feats_scratch = {}
            for s in cache.subjects:
                X = normalise(cache.x[s], norm, stats.get(s), cfg["ssl"]["scale"])
                feats_scratch[s] = encode(enc_s, X, device)

        for v in variants:
            t1 = time.time()
            if v == "demo":
                pred = _demo_predict(cache, y_fold, train_subs, test_subs, args.task)
            elif v == "bp_subject":
                pred = ridge_subject(bp, y_fold, train_subs, test_subs, task=args.task)
            elif v == "bp_window":
                pred = ridge_window(bp, y_fold, train_subs, test_subs, task=args.task)
            elif v == "bp_paper":
                pred = ridge_subject(bp_paper, y_fold, train_subs, test_subs, task=args.task)
            elif v == "bp_pls":
                pred = pls_subject(bp, y_fold, train_subs, test_subs)
            elif v == "bp_paper_pls":
                pred = pls_subject(bp_paper, y_fold, train_subs, test_subs)
            elif v == "bp_svr":
                pred = svr_subject(bp, y_fold, train_subs, test_subs)
            elif v == "ssl_linear_subject":
                pred, probe_info = ridge_subject(
                    feats_ssl, y_fold, train_subs, test_subs, task=args.task, return_model=True
                )
                import joblib

                (out_dir / "probes").mkdir(parents=True, exist_ok=True)
                joblib.dump(
                    {
                        **probe_info,
                        "train_subjects": train_subs,
                        "target": target,
                        "block": args.block,
                        "task": args.task,
                        "ssl_name": args.ssl_name,
                        "ch_names": cache.ch_names,
                    },
                    out_dir / "probes" / f"fold{k}.joblib",
                )
            elif v == "ssl_linear_window":
                pred = ridge_window(feats_ssl, y_fold, train_subs, test_subs, task=args.task)
            elif v == "scratch_linear_subject":
                pred = ridge_subject(feats_scratch, y_fold, train_subs, test_subs, task=args.task)
            elif v == "scratch_linear_window":
                pred = ridge_window(feats_scratch, y_fold, train_subs, test_subs, task=args.task)
            elif v in ("scratch_finetune", "ssl_finetune"):
                if v == "ssl_finetune":
                    encoder, _ = load_encoder(ssl_ckpt_dir / f"fold{k}.pt", device)
                else:
                    torch.manual_seed(args.seed * 100 + k)
                    np.random.seed(args.seed * 100 + k)
                    encoder = PatchTransformerEncoder(
                        n_ch=len(cache.ch_names),
                        n_t=cache.x[cache.subjects[0]].shape[1],
                        patch=cfg["ssl"]["patch"],
                        stride=cfg["ssl"]["stride"],
                        d=cfg["ssl"]["d"],
                        depth=cfg["ssl"]["depth"],
                        heads=cfg["ssl"]["heads"],
                        mlp_ratio=cfg["ssl"].get("mlp_ratio", 2.0),
                        drop=cfg["ssl"]["dropout"],
                    ).to(device)
                pred, info = finetune_deep(
                    encoder,
                    cache,
                    inner_tr,
                    inner_va,
                    test_subs,
                    y_fold,
                    norm,
                    stats,
                    device,
                    task=args.task,
                    cfg=cfg["downstream"]["finetune"],
                    seed=args.seed * 100 + k,
                    scale=cfg["ssl"]["scale"],
                    save_path=out_dir / "models" / f"fold{k}_{v}.pt",
                    enc_cfg=cfg["ssl"],
                    label_threshold=thr_fold,
                    block=args.block,
                )
            else:
                raise ValueError(v)

            for s, p in zip(test_subs, pred):
                records.append(
                    {
                        "subject": s,
                        "fold": k,
                        "variant": v,
                        "task": args.task,
                        "target": target,
                        "y_true": float(y_fold[s]),
                        "y_pred": float(p),
                    }
                )
            print(f"  {v:22s} {time.time()-t1:6.1f}s")

        print(f"  fold done in {time.time()-t0:.0f}s")

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "predictions.csv", index=False)

    metrics = {}
    expected = set(y.keys())
    for v in variants:
        sub = df[df["variant"] == v].sort_values("subject")
        if not sub["subject"].is_unique:
            raise RuntimeError(f"{v}: duplicate out-of-fold predictions per subject")
        missing = expected - set(sub["subject"])
        if missing:
            print(f"[warn] {v}: missing {len(missing)} expected subjects")
        metrics[v] = evaluate(
            sub["y_true"].to_numpy(),
            sub["y_pred"].to_numpy(),
            args.task,
            folds=sub["fold"].to_numpy() if args.task == "classification" else None,
        )
        metrics[v]["n_scored"] = int(sub["subject"].nunique())
        print(f"\n[{v}]")
        print(json.dumps(metrics[v], indent=2, ensure_ascii=False))

    # Confound check: prediction vs age / sex.
    confounds = {}
    for v in variants:
        sub = df[df["variant"] == v].sort_values("subject")
        ages = np.array([cache.age[s] for s in sub["subject"]])
        sexes = np.array([1.0 if cache.sex[s].upper().startswith("M") else 0.0 for s in sub["subject"]])
        pr = np.asarray(sub["y_pred"], float)
        from scipy.stats import pearsonr, pointbiserialr

        confounds[v] = {
            "pred_age_r": float(pearsonr(pr, ages)[0]) if np.std(ages) > 0 else None,
            "pred_sex_r": float(pointbiserialr(sexes, pr)[0]) if len(np.unique(sexes)) > 1 else None,
        }

    summary = {
        "config": str(args.config),
        "ssl_name": args.ssl_name,
        "seed": args.seed,
        "task": args.task,
        "target": target,
        "n_subjects": int(df["subject"].nunique()),
        "metrics": metrics,
        "confounds": confounds,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out_dir}/metrics.json")


if __name__ == "__main__":
    main()
