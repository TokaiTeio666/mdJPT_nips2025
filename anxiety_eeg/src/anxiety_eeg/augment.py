"""Augmentations for contrastive EEG pretraining."""
from __future__ import annotations

import torch


def augment_batch(x: torch.Tensor, strength: float = 1.0, generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply independent, label-preserving perturbations to a batch [B, C, T].

    The transforms target nuisance factors that vary across subjects and
    sessions (electrode gain, cap placement, motion) rather than the
    neurophysiological content.
    """
    b, c, t = x.shape
    dev = x.device
    g = generator

    def rand(*shape):
        return torch.rand(*shape, device=dev, generator=g)

    out = x.clone()

    # Per-sample amplitude scaling.
    scale = 1.0 + (rand(b, 1, 1) - 0.5) * 0.4 * strength
    out = out * scale

    # Per-channel gain jitter.
    gain = 1.0 + (rand(b, c, 1) - 0.5) * 0.2 * strength
    out = out * gain

    # Channel dropout: zero a small random subset of electrodes.
    n_drop = max(1, int(round(c * 0.1 * strength)))
    drop_idx = torch.rand(b, c, device=dev, generator=g).argsort(dim=1)[:, :n_drop]
    mask = torch.ones(b, c, 1, device=dev)
    mask.scatter_(1, drop_idx.unsqueeze(-1), 0.0)
    out = out * mask

    # Circular time shift (up to 200 ms at 250 Hz).
    max_shift = int(round(0.2 * strength * (t / 4.0)))
    shifts = (rand(b) * 2 - 1) * max_shift
    idx = (torch.arange(t, device=dev)[None, :] + shifts.long()[:, None]) % t
    out = torch.gather(out, 2, idx[:, None, :].expand(-1, c, -1))

    # Additive white noise at 5% of the per-sample standard deviation.
    sigma = out.std(dim=(1, 2), keepdim=True) * 0.05 * strength
    out = out + torch.randn(out.shape, device=dev, generator=g) * sigma
    return out
