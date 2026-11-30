"""Window caching, normalisation and fold construction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .data import subject_windows


@dataclass
class WindowCache:
    x: dict[str, np.ndarray]  # subject -> [N, C, T]
    block: dict[str, np.ndarray]  # subject -> [N] (0 EO, 1 EC)
    y_trait: dict[str, float]
    y_state: dict[str, float]
    age: dict[str, float]
    sex: dict[str, str]
    sfreq: float
    ch_names: list[str]

    @property
    def subjects(self) -> list[str]:
        return sorted(self.x)


def build_window_cache(
    processed: dict[str, dict],
    win_sec: float = 4.0,
    stride_sec: float = 2.0,
) -> WindowCache:
    xs, blocks = {}, {}
    y_trait, y_state, age, sex = {}, {}, {}, {}
    for subj, d in processed.items():
        xw, blk, _ = subject_windows(d, win_sec=win_sec, stride_sec=stride_sec)
        xs[subj] = xw.astype(np.float32)
        blocks[subj] = blk
        y_trait[subj] = float(d["stai_trait"])
        y_state[subj] = float(d["stai_state"])
        age[subj] = float(d["age"])
        sex[subj] = str(d["sex"])
    any_d = next(iter(processed.values()))
    return WindowCache(
        x=xs,
        block=blocks,
        y_trait=y_trait,
        y_state=y_state,
        age=age,
        sex=sex,
        sfreq=float(any_d["sfreq"]),
        ch_names=[str(c) for c in any_d["ch_names"]],
    )


def subset_by_block(cache: WindowCache, keep: int) -> WindowCache:
    """Return a copy containing only eyes-open (0) or eyes-closed (1) windows."""
    return WindowCache(
        x={s: cache.x[s][cache.block[s] == keep] for s in cache.subjects},
        block={s: cache.block[s][cache.block[s] == keep] for s in cache.subjects},
        y_trait=cache.y_trait,
        y_state=cache.y_state,
        age=cache.age,
        sex=cache.sex,
        sfreq=cache.sfreq,
        ch_names=cache.ch_names,
    )


def subject_stats(processed: dict[str, dict]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-subject per-channel mean/std of the continuous recording."""
    out = {}
    for subj, d in processed.items():
        x = d["x"].astype(np.float32)
        out[subj] = (x.mean(axis=1, keepdims=True), x.std(axis=1, keepdims=True) + 1e-6)
    return out


def normalise(
    x: np.ndarray,
    mode: str,
    stats: tuple[np.ndarray, np.ndarray] | None = None,
    scale: float = 50.0,
) -> np.ndarray:
    """Normalise windows [N, C, T].

    global  : divide by a fixed microvolt scale, preserving absolute power.
    subject : z-score each channel using the subject's whole-recording stats.
    window  : z-score each channel within each window.
    """
    if mode == "global":
        return (x / scale).astype(np.float32)
    if mode == "subject":
        if stats is None:
            raise ValueError("subject normalisation needs stats")
        mu, sd = stats
        return ((x - mu[None, :, :]) / sd[None, :, :]).astype(np.float32)
    if mode == "window":
        mu = x.mean(axis=2, keepdims=True)
        sd = x.std(axis=2, keepdims=True) + 1e-6
        return ((x - mu) / sd).astype(np.float32)
    raise ValueError(mode)


def binary_labels(
    cache: WindowCache,
    target: str = "trait",
    rule: str = "threshold",
    threshold: float = 40.0,
) -> dict[str, int]:
    y = cache.y_trait if target == "trait" else cache.y_state
    values = np.array([y[s] for s in cache.subjects])
    if rule == "threshold":
        thr = threshold
    elif rule == "median":
        thr = float(np.median(values))
    elif rule == "tertile":
        lo, hi = np.percentile(values, [33.333, 66.667])
        return {
            s: (0 if y[s] <= lo else (1 if y[s] >= hi else -1)) for s in cache.subjects
        }
    else:
        raise ValueError(rule)
    return {s: int(y[s] >= thr) for s in cache.subjects}


def make_folds(
    subjects: list[str],
    labels: dict[str, int],
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[list[str], list[str]]]:
    """Subject-grouped, class-stratified outer folds."""
    subj = np.array(subjects)
    y = np.array([labels[s] for s in subjects])
    groups = np.arange(len(subjects))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr, te in sgkf.split(np.zeros((len(subjects), 1)), y, groups):
        folds.append(([subjects[i] for i in tr], [subjects[i] for i in te]))
    return folds


def inner_split(
    train_subjects: list[str],
    labels: dict[str, int],
    frac: float = 0.2,
    seed: int = 0,
) -> tuple[list[str], list[str]]:
    """Small held-out subject set for early stopping (stratified)."""
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[str]] = {}
    for s in train_subjects:
        by_class.setdefault(labels[s], []).append(s)
    val = []
    for cls, ss in by_class.items():
        ss = sorted(ss)
        rng.shuffle(ss)
        k = max(1, int(round(len(ss) * frac)))
        val.extend(ss[:k])
    val = sorted(set(val))
    tr = [s for s in train_subjects if s not in val]
    return tr, val
