"""Self-supervised pretraining, one checkpoint per outer fold."""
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
from anxiety_eeg.ssl import pretrain  # noqa: E402
from anxiety_eeg.windows import (  # noqa: E402
    binary_labels,
    build_window_cache,
    make_folds,
    subject_stats,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--name", default="ssl_joint")
    ap.add_argument("--overrides", default="{}", help="JSON dict merged into the ssl config")
    ap.add_argument("--folds", default="all", help="'all' or comma-separated fold indices")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/ssl")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ssl_cfg = dict(cfg["ssl"])
    ssl_cfg.update(json.loads(args.overrides))
    data_cfg = cfg["data"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    processed = load_all_processed(ROOT / data_cfg["processed"])
    cache = build_window_cache(processed, data_cfg["win_sec"], data_cfg["stride_sec"])
    stats = subject_stats(processed)
    print(f"{len(cache.subjects)} subjects, "
          f"{sum(len(v) for v in cache.x.values())} windows, "
          f"window={cache.x[cache.subjects[0]].shape}")

    labels = binary_labels(cache, target="trait", rule="median")
    folds = make_folds(cache.subjects, labels, cfg["folds"]["n_splits"], args.seed)
    folds_dir = ROOT / "runs" / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    folds_path = folds_dir / f"seed{args.seed}.json"
    if not folds_path.exists():
        folds_path.write_text(
            json.dumps(
                {str(i): {"train": tr, "test": te} for i, (tr, te) in enumerate(folds)},
                indent=2,
            ),
            encoding="utf-8",
        )

    fold_ids = range(len(folds)) if args.folds == "all" else [int(x) for x in args.folds.split(",")]
    out_dir = ROOT / args.out / args.name / f"seed{args.seed}"
    for k in fold_ids:
        tr, te = folds[k]
        ckpt = out_dir / f"fold{k}.pt"
        if ckpt.exists():
            print(f"[skip] fold {k} exists: {ckpt}")
            continue
        print(f"\n=== fold {k}: {len(tr)} train / {len(te)} test subjects ===")
        pretrain(
            cache,
            tr,
            ssl_cfg,
            device,
            ckpt,
            norm_stats=stats,
            seed=args.seed * 100 + k,
        )


if __name__ == "__main__":
    main()
