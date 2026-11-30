"""Cache fold-specific SSL encoder features for downstream tuning.

For every pretraining run / seed / fold we encode all subjects with that fold's
encoder (encoding is label-free, so test subjects may pass through it) and save
one npz per (run, seed, block, fold).  This makes repeated nested model searches
cheap; the cached features are identical to those used by ``run_downstream.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anxiety_eeg.data import load_all_processed  # noqa: E402
from anxiety_eeg.downstream import encode  # noqa: E402
from anxiety_eeg.ssl import load_encoder  # noqa: E402
from anxiety_eeg.windows import (  # noqa: E402
    build_window_cache,
    normalise,
    subject_stats,
    subset_by_block,
)

OUT = ROOT / "data" / "processed" / "sslfeat"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="ssl_align")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--blocks", default="eo,ec,all")
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed = load_all_processed(ROOT / cfg["data"]["processed"])
    full = build_window_cache(processed, cfg["data"]["win_sec"], cfg["data"]["stride_sec"])
    stats = subject_stats(processed)
    norm = cfg["downstream"]["norm"]
    scale = cfg["ssl"]["scale"]

    for run in args.runs.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            ckpt_dir = ROOT / "runs" / "ssl" / run / f"seed{seed}"
            if not ckpt_dir.exists():
                print(f"skip {run} seed{seed}: no checkpoints")
                continue
            for block in args.blocks.split(","):
                cache = full if block == "all" else subset_by_block(full, 0 if block == "eo" else 1)
                for k in range(5):
                    out = OUT / run / f"seed{seed}" / block / f"fold{k}.npz"
                    if out.exists():
                        print(f"exists {out.relative_to(ROOT)}")
                        continue
                    ckpt = ckpt_dir / f"fold{k}.pt"
                    if not ckpt.exists():
                        print(f"skip missing {ckpt}")
                        continue
                    enc, ck = load_encoder(ckpt, device)
                    feats = {}
                    for s in cache.subjects:
                        X = normalise(cache.x[s], norm, stats.get(s), scale)
                        feats[s] = encode(enc, X, device).astype(np.float32)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        out,
                        **feats,
                        _meta=np.array([json.dumps({
                            "run": run, "seed": seed, "block": block, "fold": k,
                            "subjects": cache.subjects,
                        })]),
                    )
                    print(f"saved {out.relative_to(ROOT)}  {len(cache.subjects)} subj")


if __name__ == "__main__":
    main()
