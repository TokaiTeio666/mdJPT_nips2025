"""Reproduce the Fz/Pz power ridge baseline described in the STAI handoff doc.

The handoff branch reports an Fz/Pz power ridge baseline of MSE 98.04 / MAE 8.03
on ds007609, which is essentially identical to this project's SSL model
(MSE 97.7 / MAE 8.03).  This script reproduces that family of baselines under
several documented protocol choices so the report can state whether SSL really
beats a tuned simple baseline.

Protocol knobs (all taken from the handoff description):
  * average reference, 0.5-47 Hz, 125 Hz
  * each standard site = mean of its 3 nearest EGI electrodes
  * 10 s windows, starting 5 s after each block-start prompt tone (Beep)
  * block selection: first eyes-open / all blocks / eyes-open blocks only
  * absolute or total-power-relative log power
  * Fz/Pz x theta/alpha -> ridge, alpha by inner grouped CV

PSDs are cached once per subject so all variants reuse the same Welch pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anxiety_eeg.metrics import bootstrap_ci, permutation_test, regression_metrics  # noqa: E402

RAW = ROOT / "data" / "raw" / "ds007609"
OUT = ROOT / "results" / "handoff_baseline"
CACHE = ROOT / "data" / "processed" / "handoff_psd_cache.npz"
OUT.mkdir(parents=True, exist_ok=True)


def nearest_electrodes(n: int = 3) -> dict[str, list[str]]:
    import mne

    egi = mne.channels.make_standard_montage("GSN-HydroCel-257").get_positions()["ch_pos"]
    std = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    names = [x for x in egi if x != "Cz"]
    xyz = np.array([egi[x] for x in names])
    out = {}
    for site in ("Fz", "Pz"):
        d = np.linalg.norm(xyz - np.asarray(std[site])[None, :], axis=1)
        out[site] = [names[i] for i in np.argsort(d)[:n]]
    return out


def build_cache(subjects: list[str], mapping: dict[str, list[str]]) -> dict:
    """One Welch pass per subject; store 10 s PSDs per block."""
    from scipy.signal import welch

    cached = {}
    for sub in subjects:
        import mne

        p = RAW / "derivatives" / "preprocessed" / sub / "eeg" / f"{sub}_task-rest_desc-preproc_eeg.set"
        raw = mne.io.read_raw_eeglab(str(p), preload=True, verbose="ERROR")
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
        raw.filter(0.5, 47.0, method="fir", phase="zero", verbose="ERROR")
        raw.resample(125.0, npad="auto", verbose="ERROR")
        x = raw.get_data().astype(np.float64) * 1e6
        names = raw.ch_names
        beeps = [float(a["onset"]) for a in raw.annotations
                 if a["description"].lower() == "beep"]
        ev = pd.read_csv(RAW / sub / "eeg" / f"{sub}_task-rest_events.tsv", sep="\t")
        etypes = [0 if t == "eyes_open" else 1 for t in ev["trial_type"]
                  if t in ("eyes_open", "eyes_closed")]
        n = min(len(beeps), len(etypes))
        idx = {site: [names.index(c) for c in ch] for site, ch in mapping.items()}
        block_psd, block_type = [], []
        for i in range(n):
            a = int(round((beeps[i] + 5) * 125))
            b = min(int(round((beeps[i] + 55) * 125)), x.shape[1])
            w = int(10 * 125)
            seg_psds = []
            for st in range(a, b - w + 1, int(5 * 125)):
                seg = x[:, st:st + w]
                fr, psd = welch(seg, fs=125.0, nperseg=256, noverlap=128,
                                axis=-1, detrend="constant")
                sel = np.concatenate([idx["Fz"], idx["Pz"]])
                seg_psds.append(psd[sel])  # [6, F]
            if seg_psds:
                block_psd.append(np.mean(seg_psds, axis=0))
                block_type.append(etypes[i])
        if block_psd:
            cached[sub] = (np.stack(block_psd), np.asarray(block_type), fr)
    return cached


def variant_features(cached: dict, subjects: list[str], blocks: str, alpha: tuple,
                     rel: bool) -> dict[str, np.ndarray]:
    out = {}
    for s in subjects:
        if s not in cached:
            continue
        psd, types, freqs = cached[s]
        sel = np.arange(len(types))
        if blocks == "first":
            sel = sel[:1]
        elif blocks == "eoonly":
            sel = sel[types[sel] == 0]
        if not len(sel):
            continue
        rows = []
        for bi in sel:
            p = psd[bi]
            total = p[:, (freqs >= 1) & (freqs <= 45)].mean(-1)
            row = []
            for site in range(2):
                for lo, hi in ((4, 8), alpha):
                    m = (freqs >= lo) & (freqs < hi)
                    q = p[site * 3:(site + 1) * 3][:, m].mean()
                    t = total[site * 3:(site + 1) * 3].mean()
                    row.append(np.log10(q / t) if rel else np.log10(q))
            rows.append(row)
        out[s] = np.mean(np.stack(rows), 0)
    return out


def evaluate(feats: dict, y: dict, folds, label: str) -> dict:
    subs = sorted(feats)
    preds = {}
    for tr, te in folds:
        tr = [s for s in tr if s in feats]
        te = [s for s in te if s in feats]
        if not te:
            continue
        Xtr = np.stack([feats[s] for s in tr])
        Xte = np.stack([feats[s] for s in te])
        ytr = np.array([y[s] for s in tr])
        best, best_score = 1.0, -np.inf
        for a in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
            vals = []
            for itr, iva in GroupKFold(5).split(Xtr, ytr, np.arange(len(tr))):
                sc = StandardScaler().fit(Xtr[itr])
                p = Ridge(alpha=a).fit(sc.transform(Xtr[itr]), ytr[itr]).predict(sc.transform(Xtr[iva]))
                vals.append(stats.spearmanr(ytr[iva], p)[0])
            v = float(np.nanmean(vals))
            if v > best_score:
                best, best_score = a, v
        sc = StandardScaler().fit(Xtr)
        p = Ridge(alpha=best).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
        for s, val in zip(te, p):
            preds[s] = float(val)
    yy = np.array([y[s] for s in subs])
    pp = np.array([preds[s] for s in subs])
    m = regression_metrics(yy, pp)
    res = {**m, "mse": m["rmse"] ** 2, "n": len(subs)}
    print(f"  {label:42s} rho={m['spearman']:+.3f} mae={m['mae']:.2f} mse={m['rmse']**2:.1f}", flush=True)
    return res


def main() -> None:
    mapping = nearest_electrodes(3)
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    y = {s: float(ph.loc[s, "stai_state"]) for s in ph.index}
    subjects = sorted(ph.index)

    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        cached = {k: (z[k][0], z[k][1], z[k][2]) for k in z.files}
        print(f"loaded PSD cache ({len(cached)} subjects)")
    else:
        print("building PSD cache ...")
        cached = build_cache(subjects, mapping)
        np.savez_compressed(CACHE, **{k: np.array([v[0], v[1], v[2]], dtype=object) for k, v in cached.items()})
        print(f"cached {len(cached)} subjects -> {CACHE}")

    folds = [(v["train"], v["test"]) for _, v in
             sorted(json.loads((ROOT / "runs/folds/seed0.json").read_text()).items(),
                    key=lambda kv: int(kv[0]))]

    print("\nFz/Pz ridge baseline variants (fold seed 0, N=51):")
    results = {}
    for blocks in ("first", "both", "eoonly"):
        for alpha in ((8, 13), (9, 14)):
            for rel in (False, True):
                feats = variant_features(cached, subjects, blocks, alpha, rel)
                label = f"{blocks}, alpha {alpha[0]}-{alpha[1]}, {'rel' if rel else 'abs'}"
                results[label] = evaluate(feats, y, folds, label)

    best_label = min(results, key=lambda k: results[k]["mse"])
    print(f"\nbest by MSE: {best_label} -> MSE {results[best_label]['mse']:.1f}")

    # Full statistics for the canonical (handoff-documented) variant.
    canon = variant_features(cached, subjects, "first", (8, 13), False)
    subs = sorted(canon)
    preds = {}
    for tr, te in folds:
        Xtr = np.stack([canon[s] for s in tr])
        Xte = np.stack([canon[s] for s in te])
        ytr = np.array([y[s] for s in tr])
        sc = StandardScaler().fit(Xtr)
        p = Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
        for s, val in zip(te, p):
            preds[s] = float(val)
    yy = np.array([y[s] for s in subs])
    pp = np.array([preds[s] for s in subs])
    m = regression_metrics(yy, pp)
    ci = bootstrap_ci(yy, pp, "regression", "spearman", n_boot=5000, seed=0)
    perm = permutation_test(yy, pp, "regression", "spearman", n_perm=10000)
    payload = {
        "variants": results,
        "best_by_mse": best_label,
        "canonical_first_eo": {**m, "mse": m["rmse"] ** 2,
                               "spearman_ci": list(ci), "permutation": perm,
                               "protocol": "3-nearest EGI, avg ref, 0.5-47 Hz, 125 Hz, "
                                           "10 s from +5 s, first eyes-open block, Fz/Pz theta+alpha"},
    }
    (OUT / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float),
                                      encoding="utf-8")
    print(f"\nwrote {OUT / 'metrics.json'}")


if __name__ == "__main__":
    main()
