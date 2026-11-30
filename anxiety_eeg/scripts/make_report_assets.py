"""Generate all figures and result tables for the final report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    }
)
C_MAIN, C_ALT, C_GREY = "#2b6cb0", "#dd6b20", "#718096"


def _save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


def fig_dataset() -> None:
    ph = pd.read_csv(ROOT / "data/processed/phenotypes.csv")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.1))
    for ax, col, title in zip(
        axes[:3],
        ["stai_trait", "stai_state", "bis_total"],
        ["STAI-Trait", "STAI-State", "BIS total"],
    ):
        v = ph[col].dropna()
        ax.hist(v, bins=12, color=C_MAIN, alpha=0.8, edgecolor="white")
        ax.set_title(f"{title} (n={len(v)})")
        ax.set_xlabel("score")
        ax.set_ylabel("participants")
    ax = axes[3]
    s = ph[["stai_trait", "bis_total"]].dropna()
    ax.scatter(s.stai_trait, s.bis_total, s=22, color=C_MAIN, alpha=0.8)
    r = np.corrcoef(s.stai_trait, s.bis_total)[0, 1]
    ax.set_xlabel("STAI-Trait")
    ax.set_ylabel("BIS total")
    ax.set_title(f"r = {r:.2f} (n={len(s)})")
    fig.tight_layout()
    _save(fig, "fig1_dataset")


def fig_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    boxes = [
        (0.2, "Raw EEG\n256 ch, 500 Hz", "#e2e8f0"),
        (2.3, "Preprocess\n32 ch, 1-45 Hz\n250 Hz, 4 s windows", "#bee3f8"),
        (4.6, "SSL pretraining\nMAE + contrastive\n+ CORAL", "#fefcbf"),
        (6.9, "Downstream\nlinear probe /\nfine-tune", "#c6f6d5"),
        (9.2, "Cross-subject eval\n5-fold grouped CV\npermutation test", "#fed7d7"),
    ]
    for x, text, color in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.6), 1.8, 1.3, boxstyle="round,pad=0.06",
                                    facecolor=color, edgecolor="#4a5568", linewidth=1.2))
        ax.text(x + 0.9, 1.25, text, ha="center", va="center", fontsize=9)
    for x, _, _ in boxes[:-1]:
        ax.add_patch(FancyArrowPatch((x + 1.82, 1.25), (x + 2.28, 1.25),
                                     arrowstyle="-|>", mutation_scale=16, color="#4a5568"))
    ax.text(6.0, 2.35, "Training-subject-only supervision; test subjects never enter pretraining",
            ha="center", fontsize=9, color=C_ALT, style="italic")
    _save(fig, "fig2_pipeline")


def fig_replication() -> None:
    p = ROOT / "results/literature_replication_summary.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[df.band.isin(["alpha", "theta"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, target, label in zip(axes, ["stai_trait", "bis_total"], ["STAI-T", "BIS"]):
        sub = df[df.target == target]
        labels, vals, errs = [], [], []
        for ch in ("Fz", "Pz"):
            for block in ("EO", "EC"):
                for band in ("alpha", "theta"):
                    row = sub[(sub.channel == ch) & (sub.block == block) & (sub.band == band)]
                    if len(row):
                        labels.append(f"{ch}\n{block}-{band}")
                        vals.append(row.pearson_r.iloc[0])
        colors = [C_MAIN if "EO" in l else C_GREY for l in labels]
        ax.bar(range(len(vals)), vals, color=colors, alpha=0.85)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(f"{label} (n={51 if target=='stai_trait' else 46})")
        ax.set_ylabel("Pearson r")
    fig.tight_layout()
    _save(fig, "fig3_replication")


def fig_ssl_curves() -> None:
    runs = []
    for name in ("ssl_mae", "ssl_cl", "ssl_noalign", "ssl_align"):
        p = ROOT / f"runs/ssl/{name}/seed0/fold0.pt"
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            runs.append((name, pd.DataFrame(ck["history"])))
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for name, h in runs:
        axes[0].plot(h.epoch, h.mae, label=name)
        axes[1].plot(h.epoch, h.cl, label=name)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("masked reconstruction MSE")
    axes[0].set_title("MAE objective")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("NT-Xent loss")
    axes[1].set_title("Contrastive objective")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "fig4_ssl_curves")


def _load_run(name: str):
    p = ROOT / "results" / name
    mp, pp = p / "metrics.json", p / "predictions.csv"
    if not (mp.exists() and pp.exists()):
        return None, None, None
    return json.loads(mp.read_text(encoding="utf-8")), pd.read_csv(pp), p


def fig_state_scatter() -> None:
    p = ROOT / "results/state_controls_eo/predictions.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True)
    for ax, v, title in zip(
        axes,
        ["ssl_linear_subject", "scratch_linear_subject", "bp_subject"],
        ["SSL encoder + ridge", "random encoder + ridge", "band-power + ridge"],
    ):
        sub = df[df.variant == v]
        ax.scatter(sub.y_true, sub.y_pred, s=26, color=C_MAIN, alpha=0.85, edgecolor="white")
        lo, hi = 18, 70
        ax.plot([lo, hi], [lo, hi], "--", color=C_GREY, lw=1)
        rho = pd.Series(sub.y_true).corr(pd.Series(sub.y_pred), method="spearman")
        ax.set_title(f"{title}\nρ = {rho:.2f}")
        ax.set_xlabel("true STAI-State")
    axes[0].set_ylabel("predicted STAI-State")
    fig.tight_layout()
    _save(fig, "fig5_state_scatter")


def fig_state_ablation() -> None:
    runs = {
        "random enc.": ("state_controls_eo", "scratch_linear_subject"),
        "MAE": ("state_ssl_mae", "ssl_linear_subject"),
        "contrastive": ("state_ssl_cl", "ssl_linear_subject"),
        "MAE+CL": ("state_ssl_noalign", "ssl_linear_subject"),
        "MAE+CL+CORAL": ("state_controls_eo", "ssl_linear_subject"),
        "shuffled windows": ("state_ssl_shuffle", "ssl_linear_subject"),
    }
    labels, vals, lo, hi = [], [], [], []
    for label, (run, variant) in runs.items():
        m, _, _ = _load_run(run)
        if m is None or variant not in m["metrics"]:
            continue
        met = m["metrics"][variant]
        ci = met.get("spearman_ci") or [np.nan, np.nan, np.nan]
        labels.append(label)
        vals.append(met["spearman"])
        lo.append(ci[1])
        hi.append(ci[2])
    if not labels:
        return
    vals, lo, hi = np.array(vals), np.array(lo), np.array(hi)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    colors = [C_GREY if l == "random enc." else C_MAIN for l in labels]
    ax.bar(range(len(labels)), vals, color=colors, alpha=0.85)
    ax.errorbar(range(len(labels)), vals, yerr=[vals - lo, hi - vals],
                fmt="none", ecolor="black", capsize=3, lw=1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, fontsize=8)
    ax.set_ylabel("subject-level Spearman ρ (STAI-S, EO)")
    ax.set_title("Pretraining objective ablation")
    fig.tight_layout()
    _save(fig, "fig7_state_ablation")


def fig_scatter(run: str, variant: str | None = None, target_label: str = "STAI-T") -> None:
    m, df, _ = _load_run(run)
    if m is None:
        return
    variants = [v for v in m["metrics"] if v != "demo"]
    if not variants:
        return
    if variant is None:
        variant = max(variants, key=lambda v: m["metrics"][v]["spearman"])
    sub = df[df.variant == variant]
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.scatter(sub.y_true, sub.y_pred, s=34, color=C_MAIN, alpha=0.85, edgecolor="white")
    lo, hi = min(sub.y_true.min(), sub.y_pred.min()), max(sub.y_true.max(), sub.y_pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color=C_GREY, lw=1)
    met = m["metrics"][variant]
    ax.set_xlabel(f"true {target_label}")
    ax.set_ylabel(f"predicted {target_label}")
    ax.set_title(f"{variant}\nρ = {met['spearman']:.2f}, r = {met['pearson']:.2f}")
    fig.tight_layout()
    _save(fig, f"fig5_scatter_{run.split('_')[1]}")


def fig_roc(run: str) -> None:
    m, df, _ = _load_run(run)
    if m is None:
        return
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for v in ("ssl_finetune", "ssl_linear_subject", "bp_subject", "demo"):
        sub = df[df.variant == v]
        if sub.empty or sub.y_true.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(sub.y_true, sub.y_pred)
        auc = m["metrics"][v]["auc"]
        ax.plot(fpr, tpr, lw=1.8, label=f"{v} (AUC={auc:.2f})")
    ax.plot([0, 1], [0, 1], "--", color=C_GREY, lw=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("Cross-subject classification")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, "fig6_roc")


def fig_ablation() -> None:
    runs = {
        "MAE only": "ssl_mae_regression_trait_eo_seed0",
        "Contrastive only": "ssl_cl_regression_trait_eo_seed0",
        "MAE+CL": "ssl_noalign_regression_trait_eo_seed0",
        "MAE+CL+CORAL": "ssl_align_regression_trait_eo_seed0",
    }
    data = []
    for label, run in runs.items():
        m, _, _ = _load_run(run)
        if m is None:
            continue
        for v in ("ssl_linear_subject", "ssl_finetune"):
            if v in m["metrics"]:
                met = m["metrics"][v]
                ci = met.get("spearman_ci") or [np.nan, np.nan, np.nan]
                data.append(dict(config=label, variant=v, spearman=met.get("spearman"),
                                 ci_low=ci[1], ci_high=ci[2]))
    if not data:
        return
    df = pd.DataFrame(data)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    width = 0.36
    configs = list(runs)
    for i, v in enumerate(("ssl_linear_subject", "ssl_finetune")):
        sub = df[df.variant == v].set_index("config").reindex(configs)
        x = np.arange(len(configs)) + (i - 0.5) * width
        vals = sub.spearman.to_numpy(float)
        lo = sub.ci_low.to_numpy(float)
        hi = sub.ci_high.to_numpy(float)
        ax.bar(x, vals, width, label=v, color=[C_MAIN, C_ALT][i], alpha=0.85)
        ax.errorbar(x, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor="black", capsize=3, lw=1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(configs)))
    ax.set_xticklabels(configs, fontsize=8)
    ax.set_ylabel("subject-level Spearman ρ (STAI-T, EO)")
    ax.set_title("Pretraining objective ablation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "fig7_ablation")


def fig_permutation(run: str, variant: str = "ssl_finetune") -> None:
    m, df, _ = _load_run(run)
    if m is None or variant not in m["metrics"]:
        return
    sub = df[df.variant == variant]
    y, p = sub.y_true.to_numpy(float), sub.y_pred.to_numpy(float)
    rng = np.random.default_rng(0)
    from scipy.stats import spearmanr

    obs = spearmanr(y, p)[0]
    null = np.array([spearmanr(rng.permutation(y), p)[0] for _ in range(3000)])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.hist(null, bins=40, color=C_GREY, alpha=0.75)
    ax.axvline(obs, color=C_ALT, lw=2, label=f"observed ρ={obs:.2f}")
    ax.set_xlabel("Spearman ρ under label permutation")
    ax.set_ylabel("count")
    ax.set_title("Permutation null (subject level)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "fig8_permutation")


def main() -> None:
    print("figures ->", FIG)
    fig_dataset()
    fig_pipeline()
    fig_replication()
    fig_ssl_curves()
    fig_state_scatter()
    fig_state_ablation()
    fig_roc("ssl_align_classification_trait_eo_seed0")
    fig_permutation("state_controls_eo", "ssl_linear_subject")


if __name__ == "__main__":
    main()
