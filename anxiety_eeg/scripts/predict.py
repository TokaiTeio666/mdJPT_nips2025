"""Predict STAI trait anxiety from a raw EEGLAB resting-state recording.

Example:
    python scripts/predict.py --set sub-XXXX_task-rest_desc-preproc_eeg.set \
        --events sub-XXXX_task-rest_events.tsv \
        --models results/ssl_align_regression_trait_eo_seed0/models

The script mirrors the preprocessing used in training and averages the
predictions of the fold ensemble.  Output is a research score, not a diagnosis.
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

from anxiety_eeg.data import TARGET_CHANNELS, build_channel_map, read_blocks, segment_blocks  # noqa: E402
from anxiety_eeg.models import ClassificationHead, PatchTransformerEncoder, RegressionHead  # noqa: E402
from anxiety_eeg.windows import normalise  # noqa: E402


def load_recording(set_path: Path, events_path: Path, sfreq: float = 250.0) -> tuple[np.ndarray, np.ndarray]:
    import mne

    cmap = build_channel_map(ROOT / "configs/channel_map.json")
    raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose="ERROR")
    raw.set_montage(
        mne.channels.make_standard_montage("GSN-HydroCel-257"), on_missing="ignore", verbose="ERROR"
    )
    egi = [cmap[c] for c in TARGET_CHANNELS]
    raw.pick(egi, verbose="ERROR")
    raw.reorder_channels(egi)
    raw.filter(1.0, 45.0, method="fir", phase="zero", verbose="ERROR")
    if not np.isclose(raw.info["sfreq"], sfreq):
        raw.resample(sfreq, npad="auto", verbose="ERROR")
    x = raw.get_data().astype(np.float32)
    if np.percentile(np.abs(x), 99) < 1e-2:
        x = x * 1e6
    x = np.clip(x, -150.0, 150.0)

    blocks = read_blocks(events_path)
    win, lab, _ = segment_blocks(x, sfreq, blocks, 4.0, 2.0)
    return win, lab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--models", required=True, help="directory with fold*_*.pt checkpoints")
    ap.add_argument("--variant", default="ssl_finetune",
                    help="checkpoint variant to ensemble (ssl_finetune or scratch_finetune)")
    ap.add_argument("--block", default=None, choices=["all", "eo", "ec"],
                    help="defaults to the block condition recorded in the checkpoint")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpts = sorted(Path(args.models).glob(f"fold*_{args.variant}.pt"))
    if not ckpts:
        raise SystemExit(f"no {args.variant} checkpoints in {args.models}")
    extra = sorted({c.name for c in Path(args.models).glob("fold*_*.pt")} - {c.name for c in ckpts})
    if extra:
        print(f"[warn] ignoring {len(extra)} non-{args.variant} checkpoints")

    first = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    block = args.block or first.get("block", "all")
    if args.block is not None and args.block != first.get("block", "all"):
        raise SystemExit(f"requested block={args.block} but checkpoints were trained on {first.get('block')}")

    windows, block_labels = load_recording(Path(args.set), Path(args.events))
    if block != "all":
        keep = 0 if block == "eo" else 1
        windows = windows[block_labels == keep]
    if len(windows) == 0:
        raise SystemExit("no windows after block selection")
    print(f"{len(windows)} windows, shape={windows.shape}")

    preds, probs = [], []
    for ck in ckpts:
        ckpt = torch.load(ck, map_location=device, weights_only=False)
        cfg = ckpt["enc_cfg"]
        n_ch = windows.shape[1]
        n_t = windows.shape[2]
        enc = PatchTransformerEncoder(
            n_ch=n_ch,
            n_t=n_t,
            patch=cfg["patch"],
            stride=cfg["stride"],
            d=cfg["d"],
            depth=cfg["depth"],
            heads=cfg["heads"],
            mlp_ratio=cfg.get("mlp_ratio", 2.0),
            drop=cfg["dropout"],
        ).to(device)
        enc.load_state_dict(ckpt["encoder"])
        head = (RegressionHead(cfg["d"]) if ckpt["task"] == "regression" else ClassificationHead(cfg["d"])).to(device)
        head.load_state_dict(ckpt["head"])
        enc.eval()
        head.eval()

        if ckpt["norm"] == "subject":
            mu = windows.mean(axis=(0, 2))[:, None]
            sd = windows.std(axis=(0, 2))[:, None] + 1e-6
            norm_stats = (mu, sd)
        else:
            norm_stats = None
        X = normalise(windows, ckpt["norm"], norm_stats, ckpt.get("scale", 50.0))
        with torch.no_grad():
            outs = []
            for i in range(0, len(X), 512):
                pooled, _ = enc(torch.from_numpy(X[i : i + 512]).to(device))
                outs.append(head(pooled.float()).cpu().numpy())
        out = np.concatenate(outs)
        if ckpt["task"] == "regression":
            out = out * ckpt["y_std"] + ckpt["y_mean"]
            preds.append(float(out.mean()))
        else:
            probs.append(float((1 / (1 + np.exp(-out))).mean()))

    result = {
        "n_windows": int(len(windows)),
        "block": block,
        "n_models": len(ckpts),
        "disclaimer": "Research estimate of trait-anxiety self-report; not a clinical diagnosis.",
    }
    if preds:
        result["stai_trait_pred"] = round(float(np.mean(preds)), 2)
        result["stai_trait_sd_across_models"] = round(float(np.std(preds)), 2)
        result["per_model"] = [round(p, 2) for p in preds]
    if probs:
        result["high_anxiety_probability"] = round(float(np.mean(probs)), 3)
        result["per_model"] = [round(p, 3) for p in probs]
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
