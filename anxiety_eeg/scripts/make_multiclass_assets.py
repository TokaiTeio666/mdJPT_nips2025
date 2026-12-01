"""Figures for the multi-class (three-level STAI-S) downstream analysis."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
MC = ROOT / "results" / "multiclass"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "figure.facecolor": "white",
})
C_MAIN, C_ALT, C_GREY, C_GREEN = "#2b6cb0", "#dd6b20", "#718096", "#2f855a"
LEVELS = ["low", "mid", "high"]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(" ", name)


def fig_confusion():
    summary = json.loads((MC / "summary.json").read_text(encoding="utf-8"))
    # Pool confusion matrices across seeds.
    cm = np.zeros((3, 3))
    for seed in summary["fold_seeds"]:
        cm += np.array(json.loads((MC / f"metrics_seed{seed}.json").read_text())["confusion"])
    cm = cm / cm.sum()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                             gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    ax.set_xticks(range(3), LEVELS, fontsize=8.5)
    ax.set_yticks(range(3), LEVELS, fontsize=8.5)
    ax.set_xlabel("predicted level")
    ax.set_ylabel("true level")
    ax.set_title("Pooled confusion (5 fold-split seeds)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.55 else "black", fontsize=9)
    ax.grid(False)

    ax = axes[1]
    seeds = summary["fold_seeds"]
    aucs = [summary["per_seed"][k]["macro_auc"] for k in range(len(seeds))]
    bacc = [summary["per_seed"][k]["balanced_accuracy"] for k in range(len(seeds))]
    x = np.arange(len(seeds))
    ax.bar(x - 0.2, aucs, 0.4, color=C_MAIN, alpha=0.9, label="macro AUC")
    ax.bar(x + 0.2, bacc, 0.4, color=C_ALT, alpha=0.9, label="balanced acc.")
    ax.axhline(0.5, color=C_GREY, ls="--", lw=1, label="chance (AUC)")
    ax.axhline(1 / 3, color=C_GREY, ls=":", lw=1, label="chance (acc.)")
    ax.set_xticks(x, [f"seed {s}" for s in seeds])
    ax.set_ylim(0.2, 0.85)
    ax.set_ylabel("score")
    ax.set_title(f"Fold-split stability (AUC {np.mean(aucs):.3f}±{np.std(aucs, ddof=1):.3f})")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, "fig11_multiclass")


def fig_prob_by_level():
    d0 = pd.read_csv(MC / "predictions_seed0.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, k, name in zip(axes, range(3), LEVELS):
        vals = [d0[d0.true_level == t][f"p_level{k}"].values for t in range(3)]
        bp = ax.boxplot(vals, widths=0.5, patch_artist=True,
                        medianprops=dict(color="black"))
        for patch, color in zip(bp["boxes"], [C_GREEN, C_GREY, C_ALT]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        for i, v in enumerate(vals, start=1):
            ax.scatter(i + rng.normal(0, 0.05, len(v)), v, s=13, color="black",
                       alpha=0.45, zorder=3)
        ax.set_xticks([1, 2, 3], ["low", "mid", "high"], fontsize=8)
        ax.set_title(f"P(true level = {name})", fontsize=9)
        if k == 0:
            ax.set_ylabel("out-of-fold probability")
    fig.tight_layout()
    save(fig, "fig12_multiclass_prob")


if __name__ == "__main__":
    fig_confusion()
    fig_prob_by_level()
