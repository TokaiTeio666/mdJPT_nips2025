"""Predict STAI state anxiety from a resting EEG recording with the SSL probe ensemble.

Example:
    python scripts/predict_state.py --set sub-XXXX_task-rest_desc-preproc_eeg.set \
        --events sub-XXXX_task-rest_events.tsv \
        --probe-dir results/state_noalign_eo/probes \
        --ssl-dir runs/ssl/ssl_noalign/seed0

The model is an ensemble of 5 fold-specific SSL encoders + Ridge probes, trained
only on the corresponding training subjects.  Research estimate, not a
diagnosis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anxiety_eeg.data import TARGET_CHANNELS, build_channel_map, read_blocks, segment_blocks  # noqa: E402
from anxiety_eeg.downstream import encode  # noqa: E402
from anxiety_eeg.ssl import load_encoder  # noqa: E402
from anxiety_eeg.windows import normalise  # noqa: E402


def load_recording(set_path: Path, events_path: Path, sfreq: float = 250.0):
    import mne

    cmap = build_channel_map(ROOT / "configs/channel_map.json")
    raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose="ERROR")
    raw.set_montage(mne.channels.make_standard_montage("GSN-HydroCel-257"),
                    on_missing="ignore", verbose="ERROR")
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
    ap.add_argument("--probe-dir", default="results/state_noalign_eo/probes")
    ap.add_argument("--ssl-dir", default="runs/ssl/ssl_noalign/seed0")
    ap.add_argument("--block", default=None, choices=["all", "eo", "ec"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    probes = sorted(Path(ROOT / args.probe_dir).glob("fold*.joblib"))
    if not probes:
        raise SystemExit(f"no probes in {args.probe_dir}")

    windows, block_labels = load_recording(Path(args.set), Path(args.events))
    first = joblib.load(probes[0])
    block = args.block or first.get("block", "eo")
    if block != "all":
        keep = 0 if block == "eo" else 1
        windows = windows[block_labels == keep]
    if len(windows) == 0:
        raise SystemExit("no windows after block selection")
    print(f"{len(windows)} windows, block={block}")

    preds = []
    for p in probes:
        fold = p.stem.replace("fold", "")
        ck = Path(ROOT / args.ssl_dir) / f"fold{fold}.pt"
        enc, meta = load_encoder(ck, device)
        X = normalise(windows, meta["config"]["norm"], None, meta["config"].get("scale", 50.0))
        feats = encode(enc, X, device).mean(0, keepdims=True)
        probe = joblib.load(p)
        preds.append(float(probe["model"].predict(probe["scaler"].transform(feats))[0]))

    print(json.dumps({
        "target": first.get("target"),
        "stai_state_pred": round(float(np.mean(preds)), 2),
        "sd_across_folds": round(float(np.std(preds)), 2),
        "per_fold": [round(x, 2) for x in preds],
        "n_windows": int(len(windows)),
        "disclaimer": "Research estimate of state anxiety (STAI-S); not a clinical diagnosis.",
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
