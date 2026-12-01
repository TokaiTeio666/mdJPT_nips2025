"""Regression tests for leakage-critical behaviour of the evaluation pipeline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anxiety_eeg.metrics import (  # noqa: E402
    bootstrap_ci,
    multiclass_metrics,
    multiclass_permutation,
    permutation_test,
)
from anxiety_eeg.windows import binary_labels, make_folds  # noqa: E402


@pytest.fixture(scope="module")
def folds():
    p = ROOT / "runs/folds/seed0.json"
    if not p.exists():
        pytest.skip("fold file not generated")
    d = json.loads(p.read_text(encoding="utf-8"))
    return [(v["train"], v["test"]) for _, v in sorted(d.items(), key=lambda kv: int(kv[0]))]


def test_folds_are_subject_disjoint(folds):
    seen = []
    for train, test in folds:
        assert not set(train) & set(test)
        seen.extend(test)
    assert len(seen) == len(set(seen)), "a subject appears in more than one test fold"


def test_folds_cover_every_subject(folds):
    all_subjects = {s for train, test in folds for s in train + test}
    tested = {s for _, test in folds for s in test}
    assert all_subjects == tested


def test_fold_sizes_are_balanced(folds):
    sizes = [len(test) for _, test in folds]
    assert max(sizes) - min(sizes) <= 2


def test_binary_labels_uses_only_given_scores():
    class FakeCache:
        subjects = ["a", "b", "c", "d"]

    cache = FakeCache()
    cache.y_trait = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    cache.y_state = dict(cache.y_trait)
    labels = binary_labels(cache, target="trait", rule="median")
    assert labels == {"a": 0, "b": 0, "c": 1, "d": 1}


def test_permutation_is_two_sided_for_negative_effects():
    rng = np.random.default_rng(0)
    y = rng.normal(size=60)
    p = -y + rng.normal(scale=0.5, size=60)  # strong negative association
    res = permutation_test(y, p, "regression", "spearman", n_perm=500)
    assert res["observed"] < -0.5
    assert res["p_value"] < 0.01, "two-sided test must detect a reversed effect"


def test_permutation_returns_nan_for_degenerate_input():
    y = np.zeros(10)
    res = permutation_test(y, np.zeros(10), "regression", "spearman", n_perm=50)
    assert np.isnan(res["observed"]) or np.isnan(res["p_value"])


def test_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(1)
    y = rng.normal(size=80)
    p = y + rng.normal(scale=0.8, size=80)
    est, lo, hi = bootstrap_ci(y, p, "regression", "spearman", n_boot=400)
    assert lo < est < hi


def test_classification_bootstrap_handles_single_class_resamples():
    y = np.array([0, 1] * 20)
    p = np.linspace(0, 1, 40)
    est, lo, hi = bootstrap_ci(y, p, "classification", "auc", n_boot=200)
    assert 0.5 <= est <= 1.0
    assert lo <= est <= hi


def test_multiclass_perfect_prediction():
    y = np.array([0, 1, 2] * 10)
    proba = np.eye(3)[y]
    m = multiclass_metrics(y, proba, n_classes=3)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["balanced_accuracy"] == pytest.approx(1.0)
    assert m["macro_auc"] == pytest.approx(1.0)
    assert m["cohen_kappa"] == pytest.approx(1.0)
    assert m["ordinal_mae"] == pytest.approx(0.0)


def test_multiclass_chance_level():
    rng = np.random.default_rng(0)
    y = np.array([0, 1, 2] * 20)
    proba = rng.dirichlet([1, 1, 1], size=len(y))  # independent of y
    m = multiclass_metrics(y, proba, n_classes=3)
    assert 0.35 <= m["macro_auc"] <= 0.65  # near chance
    assert 0.2 <= m["balanced_accuracy"] <= 0.45


def test_multiclass_permutation_detects_signal():
    rng = np.random.default_rng(2)
    y = np.array([0, 1, 2] * 20)
    proba = np.eye(3)[y] + rng.normal(scale=0.3, size=(len(y), 3))
    res = multiclass_permutation(y, proba, "macro_auc", n_perm=500)
    assert res["observed"] > 0.8
    assert res["p_value"] < 0.01
