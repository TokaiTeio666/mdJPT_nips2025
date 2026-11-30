"""Self-supervised pretraining of the patch transformer."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler, TensorDataset

from .augment import augment_batch
from .models import (
    PatchDecoder,
    PatchTransformerEncoder,
    ProjectionHead,
    SubjectDiscriminator,
    coral_loss,
    masked_patch_mask,
    nt_xent,
)
from .windows import WindowCache, normalise


def _concat(
    cache: WindowCache,
    subjects: list[str],
    norm: str,
    stats,
    scale: float,
    shuffle_windows: bool = False,
    seed: int = 0,
):
    xs = [normalise(cache.x[s], norm, stats.get(s) if stats else None, scale) for s in subjects]
    X = np.concatenate(xs, axis=0)
    sid = np.concatenate([np.full(len(x), i, dtype=np.int64) for i, x in enumerate(xs)])
    if shuffle_windows:
        # Destroys the within-subject temporal context that masked reconstruction
        # and contrastive learning exploit, while keeping per-subject spectra.
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X))
        X, sid = X[perm], sid[perm]
    return torch.from_numpy(X), torch.from_numpy(sid)


class SubjectBalancedBatchSampler(Sampler[list[int]]):
    """Batches drawn from a small set of subjects so that subject-level
    statistics (CORAL / adversarial alignment) are estimable within a batch."""

    def __init__(
        self,
        subject_ids: np.ndarray,
        subjects_per_batch: int = 8,
        samples_per_subject: int = 16,
        steps_per_epoch: int = 40,
        seed: int = 0,
    ) -> None:
        self.by_subject = {s: np.where(subject_ids == s)[0] for s in np.unique(subject_ids)}
        self.subjects = list(self.by_subject)
        self.k = min(subjects_per_batch, len(self.subjects))
        self.m = samples_per_subject
        self.steps = steps_per_epoch
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        for _ in range(self.steps):
            chosen = self.rng.choice(self.subjects, size=self.k, replace=False)
            batch = []
            for s in chosen:
                idx = self.by_subject[s]
                batch.extend(self.rng.choice(idx, size=self.m, replace=True).tolist())
            yield batch

    def __len__(self) -> int:
        return self.steps


def pretrain(
    cache: WindowCache,
    train_subjects: list[str],
    cfg: dict,
    device: torch.device,
    out_path: str | Path,
    norm_stats=None,
    seed: int = 0,
    log=print,
) -> dict:
    """Train the encoder on unlabelled windows of ``train_subjects`` only."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()

    X, sid = _concat(
        cache,
        train_subjects,
        cfg["norm"],
        norm_stats,
        cfg.get("scale", 50.0),
        shuffle_windows=bool(cfg.get("shuffle_windows", False)),
        seed=seed,
    )
    ds = TensorDataset(X, sid)
    # Subject-balanced batches are required for CORAL/adversarial alignment, and
    # are used for every configuration so that ablations differ only in the loss.
    balanced = cfg.get("balanced_batches", True)
    if balanced:
        steps = cfg.get("steps_per_epoch") or max(1, len(X) // cfg["batch_size"])
        sampler = SubjectBalancedBatchSampler(
            sid.numpy(),
            subjects_per_batch=cfg.get("subjects_per_batch", 8),
            samples_per_subject=cfg["batch_size"] // cfg.get("subjects_per_batch", 8),
            steps_per_epoch=steps,
            seed=seed,
        )
        dl = DataLoader(ds, batch_sampler=sampler, num_workers=0, pin_memory=device.type == "cuda")
    else:
        dl = DataLoader(
            ds,
            batch_size=cfg["batch_size"],
            shuffle=True,
            drop_last=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )

    n_ch = X.shape[1]
    n_t = X.shape[2]
    enc = PatchTransformerEncoder(
        n_ch=n_ch,
        n_t=n_t,
        patch=cfg["patch"],
        stride=cfg["stride"],
        d=cfg["d"],
        depth=cfg["depth"],
        heads=cfg["heads"],
        mlp_ratio=cfg.get("mlp_ratio", 2.0),
        drop=cfg["dropout"],
    ).to(device)
    dec = PatchDecoder(cfg["d"], n_ch, cfg["patch"]).to(device)
    proj = ProjectionHead(cfg["d"]).to(device)
    n_subjects = len(train_subjects)
    disc = SubjectDiscriminator(cfg["d"], n_subjects).to(device) if cfg.get("w_adv", 0) > 0 else None

    params = list(enc.parameters()) + list(dec.parameters()) + list(proj.parameters())
    if disc is not None:
        params += list(disc.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    total_steps = max(1, len(dl) * cfg["epochs"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=total_steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = []
    step = 0
    for epoch in range(cfg["epochs"]):
        enc.train()
        agg = {"mae": 0.0, "cl": 0.0, "coral": 0.0, "adv": 0.0, "total": 0.0}
        nb = 0
        for xb, sb in dl:
            xb = xb.to(device, non_blocking=True)
            sb = sb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                mask = masked_patch_mask(xb.shape[0], enc.n_tokens, cfg["mask_ratio"], device)
                pooled, tokens = enc(xb, mask)
                target = enc.patchify(xb)  # [B, N, C*P]
                recon = dec(tokens).reshape(xb.shape[0], enc.n_tokens, -1)
                mae = ((recon - target) ** 2 * mask.unsqueeze(-1)).sum() / (
                    mask.sum() * target.shape[-1] + 1e-8
                )

                cl = xb.new_zeros(())
                if cfg.get("w_cl", 0) > 0:
                    g = torch.Generator(device=device).manual_seed(seed + step)
                    v1 = augment_batch(xb.float(), cfg.get("aug_strength", 1.0), g)
                    g = torch.Generator(device=device).manual_seed(seed + 100000 + step)
                    v2 = augment_batch(xb.float(), cfg.get("aug_strength", 1.0), g)
                    z1 = proj(enc(v1)[0])
                    z2 = proj(enc(v2)[0])
                    cl = nt_xent(z1, z2, cfg.get("temperature", 0.2))

                cor = xb.new_zeros(())
                if cfg.get("w_coral", 0) > 0:
                    cor = coral_loss(pooled.float(), sb)

                adv = xb.new_zeros(())
                if disc is not None and cfg.get("w_adv", 0) > 0:
                    lambd = min(1.0, step / max(1, cfg.get("adv_warmup", 200)))
                    adv_logits = disc(pooled.float(), lambd)
                    adv = F.cross_entropy(adv_logits, sb)

                loss = (
                    cfg.get("w_mae", 1.0) * mae
                    + cfg.get("w_cl", 0.0) * cl
                    + cfg.get("w_coral", 0.0) * cor
                    + cfg.get("w_adv", 0.0) * adv
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            nb += 1
            for k, v in (("mae", mae), ("cl", cl), ("coral", cor), ("adv", adv), ("total", loss)):
                agg[k] += float(v.detach())
            if cfg.get("max_steps") and step >= cfg["max_steps"]:
                break
        row = {k: v / max(nb, 1) for k, v in agg.items()}
        row["epoch"] = epoch
        history.append(row)
        log(f"  epoch {epoch:3d}  " + "  ".join(f"{k}={row[k]:.4f}" for k in ("mae", "cl", "coral", "adv", "total")))
        if cfg.get("max_steps") and step >= cfg["max_steps"]:
            log(f"  stopped at max_steps={cfg['max_steps']}")
            break

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder": enc.state_dict(),
            "config": cfg,
            "n_ch": n_ch,
            "n_t": n_t,
            "train_subjects": train_subjects,
            "norm_stats": {s: [stats[0].tolist(), stats[1].tolist()] for s, stats in (norm_stats or {}).items() if s in train_subjects},
            "history": history,
            "seed": seed,
        },
        out,
    )
    log(f"  saved {out}  ({time.time()-t0:.0f}s, {sum(p.numel() for p in enc.parameters())/1e3:.0f}k params)")
    return {"history": history, "path": str(out)}


def load_encoder(ckpt_path: str | Path, device: torch.device) -> tuple[PatchTransformerEncoder, dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    enc = PatchTransformerEncoder(
        n_ch=ck["n_ch"],
        n_t=ck["n_t"],
        patch=cfg["patch"],
        stride=cfg["stride"],
        d=cfg["d"],
        depth=cfg["depth"],
        heads=cfg["heads"],
        mlp_ratio=cfg.get("mlp_ratio", 2.0),
        drop=cfg["dropout"],
    ).to(device)
    enc.load_state_dict(ck["encoder"])
    return enc, ck
