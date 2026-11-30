"""Classical spectral / Hjorth features used as an interpretable baseline."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

from .data import BANDS, TARGET_CHANNELS


def hjorth(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hjorth activity, mobility and complexity along the last axis."""
    d1 = np.diff(x, axis=-1)
    d2 = np.diff(d1, axis=-1)
    var0 = np.var(x, axis=-1)
    var1 = np.var(d1, axis=-1)
    var2 = np.var(d2, axis=-1)
    activity = var0
    mobility = np.sqrt(var1 / (var0 + 1e-12))
    mob1 = np.sqrt(var2 / (var1 + 1e-12))
    complexity = mob1 / (mobility + 1e-12)
    return activity, mobility, complexity


def bandpower_features(
    windows: np.ndarray,
    sfreq: float,
    ch_names: list[str] | None = None,
    nperseg: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Extract per-window features.

    Parameters
    ----------
    windows : [N, C, T] microvolt EEG windows.
    """
    ch_names = ch_names or list(TARGET_CHANNELS)[: windows.shape[1]]
    n, c, t = windows.shape
    nperseg = nperseg or min(256, t)
    freqs, psd = welch(
        windows.astype(np.float64),
        fs=sfreq,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        axis=-1,
        detrend="constant",
    )
    psd = np.maximum(psd, 1e-12)
    total = psd[:, :, (freqs >= 1) & (freqs <= 45)].mean(-1)

    blocks, names = [], []
    band_power: dict[str, np.ndarray] = {}
    for band, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs < hi)
        p = psd[:, :, m].mean(-1)  # [N, C]
        band_power[band] = p
        blocks.append(np.log10(p))
        names += [f"logpow_{band}_{ch}" for ch in ch_names]

    for band, p in band_power.items():
        blocks.append(np.log10(p / (total + 1e-12) + 1e-12))
        names += [f"relpow_{band}_{ch}" for ch in ch_names]

    # Band ratios that are common in the anxiety literature.
    ratios = {
        "theta_alpha": band_power["theta"] / (band_power["alpha"] + 1e-12),
        "theta_beta": band_power["theta"] / (band_power["beta"] + 1e-12),
        "alpha_beta": band_power["alpha"] / (band_power["beta"] + 1e-12),
        "alpha_gamma": band_power["alpha"] / (band_power["gamma"] + 1e-12),
    }
    for name, r in ratios.items():
        blocks.append(np.log10(r + 1e-12))
        names += [f"logratio_{name}_{ch}" for ch in ch_names]

    act, mob, comp = hjorth(windows)
    blocks += [np.log10(act + 1e-12), mob, comp]
    names += [f"hjorth_activity_{ch}" for ch in ch_names]
    names += [f"hjorth_mobility_{ch}" for ch in ch_names]
    names += [f"hjorth_complexity_{ch}" for ch in ch_names]

    # Alpha peak frequency (within 7-13 Hz) per channel.
    am = (freqs >= 7) & (freqs <= 13)
    apf = freqs[am][np.argmax(psd[:, :, am], axis=-1)]
    blocks.append(apf)
    names += [f"alpha_peak_{ch}" for ch in ch_names]

    # Frontal alpha/theta asymmetry.
    idx = {ch: i for i, ch in enumerate(ch_names)}
    asym = []
    asym_names = []
    for band in ("alpha", "theta"):
        for left, right in (("F3", "F4"), ("F7", "F8")):
            if left in idx and right in idx:
                asym.append(np.log10(band_power[band][:, idx[right]] + 1e-12)
                            - np.log10(band_power[band][:, idx[left]] + 1e-12))
                asym_names.append(f"asym_{band}_{right}_minus_{left}")
    if asym:
        blocks.append(np.stack(asym, axis=1))
        names += asym_names

    X = np.concatenate(blocks, axis=1).astype(np.float32)
    return X, names
