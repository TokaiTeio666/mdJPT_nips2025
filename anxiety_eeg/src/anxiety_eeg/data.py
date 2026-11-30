"""Data access for OpenNeuro ds007609 (resting EEG + STAI).

The on-disk layout produced by ``scripts/download_data.py`` is::

    data/raw/ds007609/
        participants.tsv
        phenotype/stai.tsv
        derivatives/preprocessed/sub-XXXX/eeg/sub-XXXX_task-rest_desc-preproc_eeg.set|.fdt
        sub-XXXX/eeg/sub-XXXX_task-rest_events.tsv

``scripts/prepare_data.py`` converts this into one compressed npz per subject
under ``data/processed``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# 32-channel 10-20/10-10 subset covering frontal, central, parietal and occipital
# sites.  Resting-state anxiety work consistently implicates frontal alpha
# asymmetry and posterior alpha, so the subset keeps dense coverage there.
TARGET_CHANNELS = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8",
    "CP5", "CP1", "CP2", "CP6",
    "P7", "P3", "Pz", "P4", "P8",
    "PO7", "PO3", "PO4", "PO8",
    "O1", "Oz", "O2",
]

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def build_channel_map(cache: Path | None = None) -> dict[str, str]:
    """Map standard 10-20 names to the nearest EGI HydroCel-257 electrode.

    A greedy one-to-one assignment is used so that two target sites never map
    to the same physical electrode.
    """
    if cache is not None and Path(cache).exists():
        return json.loads(Path(cache).read_text(encoding="utf-8"))

    import mne

    egi = mne.channels.make_standard_montage("GSN-HydroCel-257").get_positions()["ch_pos"]
    std = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]

    # "Cz" in the 257-site montage is the online reference, not a recorded
    # scalp channel; EGI files contain E1..E256 only.
    egi_names = [n for n in egi if n != "Cz"]
    egi_xyz = np.array([egi[n] for n in egi_names])
    candidates = []
    for target in TARGET_CHANNELS:
        if target not in std:
            raise KeyError(f"standard montage has no {target}")
        d = np.linalg.norm(egi_xyz - np.asarray(std[target])[None, :], axis=1)
        for idx in np.argsort(d):
            candidates.append((float(d[idx]), target, egi_names[idx]))

    mapping: dict[str, str] = {}
    used: set[str] = set()
    for dist, target, egi_name in sorted(candidates):
        if target in mapping or egi_name in used:
            continue
        mapping[target] = egi_name
        used.add(egi_name)

    if len(mapping) != len(TARGET_CHANNELS):
        raise RuntimeError(f"incomplete channel map: {len(mapping)}")
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    return mapping


def load_subject_raw(
    set_path: str | Path,
    target_sfreq: float = 250.0,
    channel_map: dict[str, str] | None = None,
):
    """Load one preprocessed EEGLAB recording and return (data[C, T], ch_names).

    Data are returned in microvolts, 32 selected channels, resampled.
    """
    import mne

    channel_map = channel_map or build_channel_map()
    raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose="ERROR")
    raw.set_montage(
        mne.channels.make_standard_montage("GSN-HydroCel-257"),
        on_missing="ignore",
        verbose="ERROR",
    )
    egi_names = [channel_map[c] for c in TARGET_CHANNELS]
    missing = [n for n in egi_names if n not in raw.ch_names]
    if missing:
        raise KeyError(f"{set_path}: missing EGI channels {missing}")

    raw.pick(egi_names, verbose="ERROR")
    raw.reorder_channels(egi_names)
    if not np.isclose(raw.info["sfreq"], target_sfreq):
        raw.resample(target_sfreq, npad="auto", verbose="ERROR")

    data = raw.get_data().astype(np.float32)
    return data, list(TARGET_CHANNELS)


def read_blocks(events_path: str | Path) -> pd.DataFrame:
    ev = pd.read_csv(events_path, sep="\t")
    ev = ev[ev["trial_type"].isin(["eyes_open", "eyes_closed"])].reset_index(drop=True)
    return ev


def read_phenotypes(raw_root: str | Path) -> pd.DataFrame:
    root = Path(raw_root)
    stai = pd.read_csv(root / "phenotype" / "stai.tsv", sep="\t")
    part = pd.read_csv(root / "participants.tsv", sep="\t")
    df = part.merge(stai, on="participant_id", how="left")
    return df.set_index("participant_id")


def segment_blocks(
    data: np.ndarray,
    sfreq: float,
    blocks: pd.DataFrame,
    win_sec: float = 4.0,
    stride_sec: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut windows that lie entirely inside an eyes-open/eyes-closed block.

    Returns windows [N, C, T], block labels [N] (0=EO, 1=EC) and start samples.
    """
    win = int(round(win_sec * sfreq))
    step = int(round(stride_sec * sfreq))
    xs, labels, starts = [], [], []
    for _, row in blocks.iterrows():
        a = int(round(row["onset"] * sfreq))
        b = int(round((row["onset"] + row["duration"]) * sfreq))
        a = max(a, 0)
        b = min(b, data.shape[1])
        for s in range(a, b - win + 1, step):
            xs.append(data[:, s : s + win])
            labels.append(0 if row["trial_type"] == "eyes_open" else 1)
            starts.append(s)
    if not xs:
        return np.empty((0, data.shape[0], win), np.float32), np.array([], int), np.array([], int)
    return np.stack(xs).astype(np.float32), np.asarray(labels), np.asarray(starts)


def load_processed(subject: str, processed_root: str | Path = "data/processed") -> dict:
    return dict(np.load(Path(processed_root) / f"{subject}.npz", allow_pickle=True))


def load_all_processed(processed_root: str | Path = "data/processed") -> dict[str, dict]:
    root = Path(processed_root)
    out = {}
    for p in sorted(root.glob("sub-*.npz")):
        out[p.stem] = dict(np.load(p, allow_pickle=True))
    return out


def subject_table(processed_root: str | Path = "data/processed") -> pd.DataFrame:
    """One row per subject with phenotype and window counts."""
    rows = []
    for subj, d in load_all_processed(processed_root).items():
        x = d["x"]
        blocks = d["blocks"]
        rows.append(
            {
                "participant_id": subj,
                "stai_state": float(d["stai_state"]),
                "stai_trait": float(d["stai_trait"]),
                "age": float(d["age"]),
                "sex": str(d["sex"]),
                "n_samples": x.shape[1],
                "n_eo": int((blocks == 0).sum()),
                "n_ec": int((blocks == 1).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("participant_id").sort_index()


def subject_windows(d: dict, win_sec: float = 4.0, stride_sec: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Re-segment a processed subject dict into windows."""
    blocks = pd.DataFrame(
        {
            "onset": d["block_onsets"],
            "duration": d["block_durations"],
            "trial_type": np.where(d["block_types"] == 0, "eyes_open", "eyes_closed"),
        }
    )
    return segment_blocks(d["x"], float(d["sfreq"]), blocks, win_sec, stride_sec)
