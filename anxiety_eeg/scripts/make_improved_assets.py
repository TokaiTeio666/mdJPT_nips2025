"""Figures for the improved downstream results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "figure.facecolor": "white",
})
C_MAIN, C_ALT, C_GREY, C_GREEN = "#2b6cb0", "#dd6b20", "#718096", "#2f855a"
IMP = ROOT / "results" / "improved"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(" ", name)


def fig_roc_new():
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    y = ph["stai_state"]
    subjects = list(y.index)
    import exp_improve as E

    folds = E.folds_for(0)
    clf = pd.read_csv(IMP / "classification_aperiodic_preds.csv")
    d0 = clf[clf.seed == 0].set_index("subject")
    ap = {s: float(d0.loc[s, "prob"]) for s in subjects}
    ssl = json.loads((IMP / "regression_ssl_noalign_seed0.json").read_text())["predictions"]
    bp = pd.read_csv(IMP / "classification_bandpower_preds.csv")
    b0 = bp[bp.seed == 0].set_index("subject")["prob"].to_dict()
    sslv = {s: float(ssl[s]) for s in subjects}

    grid = np.linspace(0, 1, 101)

    def mean_roc(scores):
        tprs, aucs = [], []
        for tr, te in folds:
            thr = np.median([y[s] for s in tr])
            lab = np.array([int(y[s] >= thr) for s in te])
            sc = np.array([scores[s] for s in te])
            if len(np.unique(lab)) < 2:
                continue
            fpr, tpr, _ = roc_curve(lab, sc)
            tprs.append(np.interp(grid, fpr, tpr))
            aucs.append(roc_auc_score(lab, sc))
        return grid, np.mean(tprs, 0), float(np.mean(aucs))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    for scores, label, color, lw in [
        (ap, "Aperiodic features + L2 logistic", C_MAIN, 2.2),
        (sslv, "SSL ridge score", C_GREEN, 1.6),
        (b0, "Raw band power + logistic", C_ALT, 1.4),
    ]:
        fpr, tpr, auc = mean_roc(scores)
        ax.plot(fpr, tpr, color=color, lw=lw, label=f"{label} (mean AUC={auc:.2f})")
    ax.plot([0, 1], [0, 1], "--", color=C_GREY, lw=1, label="chance")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("STAI-S median split (EO), mean ROC over 5 folds")
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1]
    c = pd.read_csv(IMP / "classification_aperiodic.csv")
    x = np.arange(len(c))
    ax.bar(x - 0.2, c.auc, 0.4, color=C_MAIN, alpha=0.9, label="AUC")
    ax.bar(x + 0.2, c.balanced_accuracy, 0.4, color=C_ALT, alpha=0.9, label="balanced acc.")
    ax.axhline(0.5, color=C_GREY, ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"seed {s}" for s in c.seed])
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("score")
    ax.set_title(f"Five fold-split seeds (AUC {c.auc.mean():.3f}±{c.auc.std(ddof=1):.3f})")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    fig.tight_layout()
    save(fig, "fig6_roc")


def fig_tuning():
    t = pd.read_csv(IMP / "tuning_table_seed0.csv")
    fams = ["Ridge", "PLS", "SVR", "ElasticNet", "PCA+Ridge"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    width = 0.38
    for ax, col, ylabel, title in [
        (axes[0], "spearman", "subject-level Spearman ρ", "Ranking performance"),
        (axes[1], "mse", "MSE (score$^2$)", "Squared error"),
    ]:
        for i, run in enumerate(["ssl_align", "ssl_noalign"]):
            sub = t[t.run == run].set_index("family").reindex(fams)
            vals = sub[col].to_numpy(float)
            ax.bar(np.arange(len(fams)) + (i - 0.5) * width, vals, width,
                   label=run.replace("ssl_", ""), color=[C_ALT, C_MAIN][i], alpha=0.9)
        ax.set_xticks(np.arange(len(fams)))
        ax.set_xticklabels(fams, rotation=15, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if col == "spearman":
            ax.axhline(0, color="black", lw=0.8)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig9_tuning")


def fig_aperiodic():
    clf = pd.read_csv(IMP / "classification_aperiodic_preds.csv")
    d0 = clf[clf.seed == 0]
    low = d0[d0.label == 0]["prob"].values
    high = d0[d0.label == 1]["prob"].values
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]
    bp = ax.boxplot([low, high], widths=0.45, patch_artist=True,
                    medianprops=dict(color="black"))
    for patch, color in zip(bp["boxes"], [C_GREEN, C_ALT]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    rng = np.random.default_rng(0)
    for i, vals in enumerate([low, high], start=1):
        ax.scatter(i + rng.normal(0, 0.045, len(vals)), vals, s=14,
                   color="black", alpha=0.45, zorder=3)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["low STAI-S", "high STAI-S"])
    ax.set_ylabel("OOF classifier probability")
    ax.set_title("Held-out classifier scores by group")

    ax = axes[1]
    labels = ["1/f slope (32)", "residual band power (160)", "both (192)"]
    vals = [0.575, 0.684, 0.712]
    ax.bar(range(3), vals, color=[C_GREY, C_ALT, C_MAIN], alpha=0.9)
    ax.axhline(0.5, color="black", ls="--", lw=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.4, 0.8)
    ax.set_ylabel("AUC (seed 0, CV)")
    ax.set_title("Feature ablation")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    save(fig, "fig10_aperiodic")


def fig_state_scatter_new():
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    y = {s: float(ph.loc[s, "stai_state"]) for s in ph.index}
    final = json.loads((IMP / "regression_ssl_noalign_seed0.json").read_text())["predictions"]
    align = json.loads((IMP / "regression_ssl_align_seed0.json").read_text())["predictions"]
    old = pd.read_csv(ROOT / "results/state_controls_eo/predictions.csv")
    bp = old[old.variant == "bp_subject"].set_index("subject")["y_pred"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharex=True, sharey=True)
    for ax, preds, title in [
        (axes[0], final, "MAE+CL encoder + ridge"),
        (axes[1], align, "MAE+CL+CORAL encoder + ridge"),
        (axes[2], bp.to_dict(), "band power + ridge"),
    ]:
        xs = [y[s] for s in ph.index]
        ys = [preds[s] for s in ph.index]
        ax.scatter(xs, ys, s=26, color=C_MAIN, alpha=0.85, edgecolor="white")
        ax.plot([18, 70], [18, 70], "--", color=C_GREY, lw=1)
        rho = pd.Series(xs).corr(pd.Series(ys), method="spearman")
        ax.set_title(f"{title}\nρ = {rho:.2f}")
        ax.set_xlabel("true STAI-S")
    axes[0].set_ylabel("predicted STAI-S")
    fig.tight_layout()
    save(fig, "fig5_state_scatter")


def fig_permutation_new():
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv").set_index("participant_id")
    y = ph["stai_state"].values
    preds = json.loads((IMP / "regression_ssl_noalign_seed0.json").read_text())["predictions"]
    p = np.array([preds[s] for s in ph.index])
    from scipy.stats import spearmanr

    obs = spearmanr(y, p)[0]
    rng = np.random.default_rng(0)
    null = np.array([spearmanr(rng.permutation(y), p)[0] for _ in range(3000)])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.hist(null, bins=40, color=C_GREY, alpha=0.75)
    ax.axvline(obs, color=C_ALT, lw=2, label=f"observed ρ={obs:.2f}")
    ax.set_xlabel("Spearman ρ under label permutation")
    ax.set_ylabel("count")
    ax.set_title("Permutation null (subject level)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig8_permutation")


if __name__ == "__main__":
    print("improved figures ->", FIG)
    fig_roc_new()
    fig_tuning()
    fig_aperiodic()
    fig_state_scatter_new()
    fig_permutation_new()
