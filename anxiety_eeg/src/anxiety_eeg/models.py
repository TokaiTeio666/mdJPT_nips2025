"""Encoders and heads used for self-supervised pretraining and downstream tasks."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchTransformerEncoder(nn.Module):
    """Time-patch transformer operating on multi-channel EEG windows.

    A window [B, C, T] is split into overlapping patches of ``patch`` samples.
    Each patch is flattened across channels and linearly projected to ``d``
    dimensions, so the same weights see all channels and all time positions.
    """

    def __init__(
        self,
        n_ch: int = 32,
        n_t: int = 1000,
        patch: int = 50,
        stride: int = 25,
        d: int = 128,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: float = 2.0,
        drop: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch = patch
        self.stride = stride
        self.n_ch = n_ch
        self.n_t = n_t
        self.n_tokens = (n_t - patch) // stride + 1
        self.d = d
        self.proj = nn.Linear(n_ch * patch, d)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens + 1, d))
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=heads,
            dim_feedforward=int(d * mlp_ratio),
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T] -> [B, N, C*P]
        p = x.unfold(2, self.patch, self.stride)  # [B, C, N, P]
        b, c, n, q = p.shape
        return p.permute(0, 2, 1, 3).reshape(b, n, c * q)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        tokens = self.proj(self.patchify(x))
        if mask is not None:
            tokens = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(tokens), tokens)
        b = tokens.shape[0]
        h = torch.cat([self.cls_token.expand(b, -1, -1), tokens], dim=1) + self.pos
        h = self.norm(self.encoder(h))
        return h[:, 0], h[:, 1:]


class PatchDecoder(nn.Module):
    """Reconstruct flattened patches from encoder token outputs."""

    def __init__(self, d: int = 128, n_ch: int = 32, patch: int = 50):
        super().__init__()
        self.n_ch = n_ch
        self.patch = patch
        self.net = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, n_ch * patch),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, _ = tokens.shape
        return self.net(tokens).reshape(b, n, self.n_ch, self.patch)


class ProjectionHead(nn.Module):
    def __init__(self, d: int = 128, hidden: int = 128, out: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class EEGNetEncoder(nn.Module):
    """Compact EEGNet-style CNN baseline (Lawhern et al., 2018)."""

    def __init__(
        self,
        n_ch: int = 32,
        n_t: int = 1000,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel: int = 64,
        drop: float = 0.25,
        out_dim: int = 128,
    ) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel), padding="same", bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(drop),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F2, (1, 16), padding="same", bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(drop),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_ch, n_t)
            h = self.block2(self.block1(dummy))
        self.flat_dim = h.flatten(1).shape[1]
        self.out = nn.Sequential(nn.Flatten(), nn.Linear(self.flat_dim, out_dim), nn.GELU())
        self.d = out_dim

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        h = self.block1(x.unsqueeze(1))
        h = self.block2(h)
        return self.out(h)


class RegressionHead(nn.Module):
    def __init__(self, d: int = 128, hidden: int = 64, drop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ClassificationHead(nn.Module):
    def __init__(self, d: int = 128, hidden: int = 64, drop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class OrdinalHead(nn.Module):
    """Cumulative-logit head for ordinal anxiety levels (low/mid/high)."""

    def __init__(self, d: int = 128, n_levels: int = 3, hidden: int = 64, drop: float = 0.2):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(drop))
        self.logits = nn.Linear(hidden, n_levels - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits(self.trunk(x))


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class SubjectDiscriminator(nn.Module):
    def __init__(self, d: int = 128, n_subjects: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, n_subjects))

    def forward(self, x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        return self.net(grad_reverse(x, lambd))


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """SimCLR loss between two views (in-batch negatives)."""
    b = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = z @ z.t() / temperature
    sim.fill_diagonal_(-1e4)
    # positives: i <-> i+b
    targets = torch.cat([torch.arange(b, 2 * b), torch.arange(0, b)]).to(z.device)
    return F.cross_entropy(sim, targets)


def coral_loss(feats: torch.Tensor, subject_ids: torch.Tensor, min_per_subject: int = 8) -> torch.Tensor:
    """Align per-subject second-order statistics to the batch statistics."""
    d = feats.shape[1]
    eye = torch.eye(d, device=feats.device, dtype=feats.dtype) * 1e-3
    mu = feats.mean(0, keepdim=True)
    centered = feats - mu
    cov_all = centered.t() @ centered / max(feats.shape[0] - 1, 1) + eye
    total = feats.new_zeros(())
    n = 0
    for s in subject_ids.unique():
        fs = feats[subject_ids == s]
        if fs.shape[0] < min_per_subject:
            continue
        c = fs - fs.mean(0, keepdim=True)
        cov_s = c.t() @ c / max(fs.shape[0] - 1, 1) + eye
        total = total + ((cov_s - cov_all) ** 2).sum() / (4 * d * d)
        total = total + ((fs.mean(0) - mu.squeeze(0)) ** 2).mean()
        n += 1
    return total / max(n, 1)


def masked_patch_mask(b: int, n: int, ratio: float, device) -> torch.Tensor:
    """Boolean mask [B, N], True = masked."""
    n_mask = max(1, int(round(n * ratio)))
    scores = torch.rand(b, n, device=device)
    idx = scores.argsort(dim=1)[:, :n_mask]
    mask = torch.zeros(b, n, dtype=torch.bool, device=device)
    mask.scatter_(1, idx, True)
    return mask


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
