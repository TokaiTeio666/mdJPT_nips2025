"""Write a corrected copy of the processed dataset.

Five ds007609 subjects have an events.tsv timeline that is shifted by
5.95-31.31 s relative to the prompt tones stored in the preprocessed EEGLAB
file.  This script replaces ``block_onsets`` with the in-file Beep onsets and
writes everything else unchanged to ``data/processed_corrected``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed"
DST = ROOT / "data" / "processed_corrected"
RAW = ROOT / "data" / "raw" / "ds007609"


def beep_onsets(sub: str) -> list[float]:
    import mne

    p = RAW / "derivatives" / "preprocessed" / sub / "eeg" / f"{sub}_task-rest_desc-preproc_eeg.set"
    raw = mne.io.read_raw_eeglab(str(p), preload=False, verbose="ERROR")
    return [float(a["onset"]) for a in raw.annotations if a["description"].lower() == "beep"]


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    cache_path = SRC / "corrected_beep_onsets.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    changed = []
    for npz in sorted(SRC.glob("sub-*.npz")):
        sub = npz.stem
        d = dict(np.load(npz, allow_pickle=True))
        beeps = cache.get(sub)
        if beeps is None:
            beeps = beep_onsets(sub)
            cache[sub] = beeps
        if len(beeps) >= len(d["block_onsets"]):
            new = np.asarray(beeps[: len(d["block_onsets"])], dtype=float)
            if np.abs(new - d["block_onsets"]).max() > 1e-6:
                changed.append((sub, float(np.abs(new - d["block_onsets"]).max())))
            d["block_onsets"] = new
        np.savez_compressed(DST / npz.name, **d)

    cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    for name in ("phenotypes.csv", "subjects.csv"):
        p = SRC / name
        if p.exists():
            (DST / name).write_bytes(p.read_bytes())
    print(f"wrote {len(list(DST.glob('sub-*.npz')))} subjects -> {DST}")
    print("corrected subjects:")
    for sub, diff in sorted(changed, key=lambda x: -x[1]):
        print(f"  {sub}: max |shift| = {diff:.2f} s")


if __name__ == "__main__":
    main()
