"""Representation probes: eyes-open vs eyes-closed decoding and subject identity.

These probes characterise what the self-supervised encoder represents.  A useful
encoder should generalise eyes-open/closed decoding to held-out subjects; a
subject-aligned encoder should reduce subject identifiability.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anxiety_eeg.data import load_all_processed  # noqa: E402
from anxiety_eeg.downstream import encode  # noqa: E402
from anxiety_eeg.metrics import classification_metrics  # noqa: E402
from anxiety_eeg.ssl import load_encoder  # noqa: E402
from anxiety_eeg.windows import build_window_cache, normalise, subject_stats  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="ssl_align,ssl_noalign,ssl_mae,ssl_cl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/probes.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed = load_all_processed(ROOT / "data/processed")
    cache = build_window_cache(processed)
    stats = subject_stats(processed)
    folds = json.loads((ROOT / "runs/folds" / f"seed{args.seed}.json").read_text(encoding="utf-8"))

    results = {}
    for name in args.names.split(","):
        eo_scores, subj_scores = [], []
        for k, fold in folds.items():
            ckpt = ROOT / "runs/ssl" / name / f"seed{args.seed}" / f"fold{k}.pt"
            if not ckpt.exists():
                continue
            enc, ck = load_encoder(ckpt, device)
            train = fold["train"]
            feats, blocks, subjects = [], [], []
            for s in train:
                X = normalise(cache.x[s], ck["config"]["norm"], stats[s], ck["config"].get("scale", 50.0))
                feats.append(encode(enc, X, device))
                blocks.append(cache.block[s])
                subjects.append(np.full(len(X), s))
            F = np.concatenate(feats)
            B = np.concatenate(blocks)
            S = np.concatenate(subjects)

            # EO/EC decoding on held-out subjects.
            gkf = GroupKFold(n_splits=5)
            p = np.zeros_like(B, dtype=float)
            for tr, te in gkf.split(F, B, S):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
                clf.fit(F[tr], B[tr])
                p[te] = clf.predict_proba(F[te])[:, 1]
            eo_scores.append(classification_metrics(B, p)["auc"])

            # Subject identity on held-out windows of the *same* subjects.
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            correct, total = 0, 0
            for tr, te in skf.split(F, S):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
                clf.fit(F[tr], S[tr])
                correct += int((clf.predict(F[te]) == S[te]).sum())
                total += len(te)
            subj_scores.append(correct / total)
        results[name] = {
            "eo_ec_auc_mean": float(np.nanmean(eo_scores)),
            "eo_ec_auc_sd": float(np.nanstd(eo_scores)),
            "subject_accuracy_mean": float(np.nanmean(subj_scores)),
            "subject_accuracy_sd": float(np.nanstd(subj_scores)),
            "n_folds": len(eo_scores),
        }
        print(name, json.dumps(results[name]))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
