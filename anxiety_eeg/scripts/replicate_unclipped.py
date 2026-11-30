"""Sensitivity check: published correlations without amplitude clipping."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anxiety_eeg.data import TARGET_CHANNELS, build_channel_map, load_subject_raw, read_blocks  # noqa: E402

RAW = ROOT / "data/raw/ds007609"


def main() -> None:
    ch_map = build_channel_map(ROOT / "configs/channel_map.json")
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    rows = []
    for subj in sorted(ph.index):
        set_path = RAW / "derivatives/preprocessed" / subj / "eeg" / f"{subj}_task-rest_desc-preproc_eeg.set"
        x, names = load_subject_raw(set_path, 250.0, ch_map)  # microvolts? no: volts
        # load_subject_raw returns volts; convert to microvolts here
        x = x * 1e6
        idcs = {ch: names.index(ch) for ch in ("Fz", "Pz")}
        blocks = read_blocks(RAW / subj / "eeg" / f"{subj}_task-rest_events.tsv")
        for ch in ("Fz", "Pz"):
            for typ, label in (("eyes_open", "EO"), ("eyes_closed", "EC")):
                segs = []
                for _, r in blocks[blocks.trial_type == typ].iterrows():
                    a, z = int(r.onset * 250), int((r.onset + r.duration) * 250)
                    seg = x[idcs[ch], max(a, 0) : min(z, x.shape[1])]
                    n = 500
                    for s in range(0, len(seg) - n + 1, n):
                        segs.append(seg[s : s + n])
                if not segs:
                    continue
                f, p = welch(np.stack(segs), fs=250, nperseg=500, axis=-1)
                spec = p.mean(0)
                rows.append(
                    {
                        "participant_id": subj,
                        "channel": ch,
                        "block": label,
                        "theta": float(spec[(f >= 4) & (f < 8)].mean()),
                        "alpha": float(spec[(f >= 9) & (f < 14)].mean()),
                        "stai_trait": ph.loc[subj, "stai_trait"],
                        "bis_total": ph.loc[subj, "bis_total"],
                    }
                )
        print(f"[ok] {subj}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/literature_replication_unclipped.csv", index=False)
    out = []
    for ch in ("Fz", "Pz"):
        for block in ("EO", "EC"):
            for band in ("theta", "alpha"):
                for target in ("stai_trait", "bis_total"):
                    s = df[(df.channel == ch) & (df.block == block)][[band, target]].dropna()
                    r, p = pearsonr(np.log10(s[band] + 1e-12), s[target])
                    out.append(dict(channel=ch, block=block, band=band, target=target,
                                    n=len(s), r=round(float(r), 3), p=round(float(p), 4)))
    res = pd.DataFrame(out)
    res.to_csv(ROOT / "results/literature_replication_unclipped_summary.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
