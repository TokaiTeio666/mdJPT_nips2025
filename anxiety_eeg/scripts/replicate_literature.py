"""Replicate the source paper's zero-order spectral correlations.

Shalamberidze et al. (2025) reported, for STAI-T (N=51):
  Fz eyes-open alpha r = -0.31, Pz eyes-open alpha r = -0.28,
and for the BIS anxiety subscale a stronger multivariate model.
This script computes the same zero-order correlations with our preprocessing,
which serves as a sanity check that the pipeline preserves the published signal.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anxiety_eeg.data import load_all_processed  # noqa: E402


def block_power(x: np.ndarray, sfreq: float, blocks, ch_idx: int) -> dict[int, float]:
    """Mean band power for theta/alpha in each EO/EC block."""
    out = {}
    for b in (0, 1):
        segs = []
        for onset, dur, typ in blocks:
            if int(typ) != b:
                continue
            a, z = int(onset * sfreq), int((onset + dur) * sfreq)
            a, z = max(a, 0), min(z, x.shape[1])
            seg = x[ch_idx, a:z]
            n = int(2 * sfreq)
            for s in range(0, len(seg) - n + 1, n):
                segs.append(seg[s : s + n])
        if not segs:
            out[b] = np.nan
            continue
        f, p = welch(np.stack(segs), fs=sfreq, nperseg=int(2 * sfreq), axis=-1)
        spec = p.mean(0)
        out[b] = {
            "theta": float(spec[(f >= 4) & (f < 8)].mean()),
            "alpha": float(spec[(f >= 9) & (f < 14)].mean()),
            "alpha8_13": float(spec[(f >= 8) & (f < 13)].mean()),
        }
    return out


def main() -> None:
    processed = load_all_processed(ROOT / "data/processed")
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    from anxiety_eeg.data import TARGET_CHANNELS

    idx = {ch: i for i, ch in enumerate(TARGET_CHANNELS)}
    rows = []
    for subj, d in processed.items():
        blocks = list(zip(d["block_onsets"], d["block_durations"], d["block_types"]))
        for ch in ("Fz", "Pz"):
            bp = block_power(d["x"], float(d["sfreq"]), blocks, idx[ch])
            for b, name in ((0, "EO"), (1, "EC")):
                if isinstance(bp[b], dict):
                    rows.append(
                        {
                            "participant_id": subj,
                            "channel": ch,
                            "block": name,
                            **{k: np.log10(v + 1e-12) for k, v in bp[b].items()},
                            "stai_trait": ph.loc[subj, "stai_trait"],
                            "stai_state": ph.loc[subj, "stai_state"],
                            "bis_total": ph.loc[subj, "bis_total"],
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/literature_replication.csv", index=False)

    res = []
    for ch in ("Fz", "Pz"):
        for block in ("EO", "EC"):
            for band in ("theta", "alpha", "alpha8_13"):
                sub = df[(df.channel == ch) & (df.block == block)]
                for target in ("stai_trait", "bis_total"):
                    s = sub[[band, target]].dropna()
                    r, p = pearsonr(s[band], s[target])
                    rho, p2 = spearmanr(s[band], s[target])
                    res.append(
                        {
                            "channel": ch,
                            "block": block,
                            "band": band,
                            "target": target,
                            "n": len(s),
                            "pearson_r": round(float(r), 3),
                            "p": round(float(p), 4),
                            "spearman_rho": round(float(rho), 3),
                            "spearman_p": round(float(p2), 4),
                        }
                    )
    out = pd.DataFrame(res)
    out.to_csv(ROOT / "results/literature_replication_summary.csv", index=False)
    print(out.to_string(index=False))
    (ROOT / "results/literature_replication.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
