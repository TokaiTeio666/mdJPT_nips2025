"""Convert raw ds007609 EEGLAB files into per-subject npz arrays.

Output per subject:
    x            float32 [32, T]   continuous preprocessed EEG (microvolts)
    sfreq        float
    ch_names     <U8 [32]
    block_onsets float64 [4]
    block_durations float64 [4]
    block_types  int8 [4]          0 = eyes open, 1 = eyes closed
    stai_state, stai_trait, age, sex
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anxiety_eeg.data import (  # noqa: E402
    TARGET_CHANNELS,
    build_channel_map,
    read_blocks,
    read_phenotypes,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/ds007609")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--sfreq", type=float, default=250.0)
    ap.add_argument("--channel-map", default="configs/channel_map.json")
    args = ap.parse_args()

    raw_root = Path(args.raw)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    ch_map = build_channel_map(Path(args.channel_map))
    pheno = read_phenotypes(raw_root)
    print(f"channel map: {len(ch_map)} sites -> EGI electrodes")

    rows = []
    for subj in sorted(pheno.index):
        set_path = (
            raw_root
            / "derivatives"
            / "preprocessed"
            / subj
            / "eeg"
            / f"{subj}_task-rest_desc-preproc_eeg.set"
        )
        events_path = raw_root / subj / "eeg" / f"{subj}_task-rest_events.tsv"
        if not set_path.exists():
            print(f"[skip] {subj}: no preprocessed .set")
            continue

        import mne

        raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose="ERROR")
        raw.set_montage(
            mne.channels.make_standard_montage("GSN-HydroCel-257"),
            on_missing="ignore",
            verbose="ERROR",
        )
        ch_names_target = TARGET_CHANNELS
        egi_names = [ch_map[c] for c in ch_names_target]
        raw.pick(egi_names, verbose="ERROR")
        raw.reorder_channels(egi_names)
        # Remove residual slow drift and line noise, then resample.
        raw.filter(1.0, 45.0, method="fir", phase="zero", verbose="ERROR")
        if not np.isclose(raw.info["sfreq"], args.sfreq):
            raw.resample(args.sfreq, npad="auto", verbose="ERROR")
        data = raw.get_data().astype(np.float32)
        # MNE returns volts for EEGLAB files; normalise to microvolts.
        p99 = np.percentile(np.abs(data), 99)
        if p99 < 1e-2:
            data = data * 1e6
            p99 = p99 * 1e6
        elif p99 > 1e3:
            print(f"[warn] {subj}: unexpected amplitude scale p99={p99:.1f}")
        # Extremely large residual artifacts (e.g. electrode pops) would dominate
        # both spectral features and deep models; clip at +/-150 uV.
        data = np.clip(data, -150.0, 150.0)
        ch_names = list(ch_names_target)

        blocks = read_blocks(events_path)
        rec = pheno.loc[subj]
        np.savez_compressed(
            out_root / f"{subj}.npz",
            x=data.astype(np.float32),
            sfreq=np.float32(args.sfreq),
            ch_names=np.asarray(ch_names),
            block_onsets=blocks["onset"].to_numpy(np.float64),
            block_durations=blocks["duration"].to_numpy(np.float64),
            block_types=(blocks["trial_type"] == "eyes_closed").to_numpy(np.int8),
            stai_state=np.float32(rec["stai_state"]),
            stai_trait=np.float32(rec["stai_trait"]),
            age=np.float32(rec["age"]),
            sex=str(rec["sex"]),
        )
        rows.append(
            {
                "participant_id": subj,
                "stai_state": float(rec["stai_state"]),
                "stai_trait": float(rec["stai_trait"]),
                "age": float(rec["age"]),
                "sex": str(rec["sex"]),
                "n_channels": data.shape[0],
                "n_samples": data.shape[1],
                "duration_s": data.shape[1] / args.sfreq,
                "p99_uV": float(p99 if p99 >= 1e-2 else p99 * 1e6),
            }
        )
        print(f"[ok] {subj}  {data.shape}  {data.shape[1]/args.sfreq:.1f}s  "
              f"STAI-T={rec['stai_trait']:.0f}")

    meta = pd.DataFrame(rows).set_index("participant_id")
    meta.to_csv(out_root / "subjects.csv")
    print(f"\nwrote {len(meta)} subjects -> {out_root}")
    print(meta[["stai_trait", "stai_state", "age"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
