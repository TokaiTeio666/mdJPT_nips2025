"""Downstream regression / classification models and evaluation helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch.utils.data import DataLoader, TensorDataset

from .metrics import classification_metrics, regression_metrics
from .models import ClassificationHead, RegressionHead
from .windows import WindowCache, normalise


@torch.no_grad()
def encode(
    encoder: torch.nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    encoder.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        pooled, _ = encoder(xb)
        outs.append(pooled.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def _standardise(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(train)
    return sc.transform(train), sc.transform(test)


def subject_pool(feats: dict[str, np.ndarray], subjects: list[str], with_std: bool = False) -> np.ndarray:
    rows = []
    for s in subjects:
        f = feats[s]
        row = [f.mean(0)]
        if with_std:
            row.append(f.std(0))
        rows.append(np.concatenate(row))
    return np.stack(rows)


def array_pool(feats: dict[str, np.ndarray], subjects: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = np.concatenate([feats[s] for s in subjects], axis=0)
    sid = np.concatenate([np.full(len(feats[s]), i) for i, s in enumerate(subjects)])
    return X, sid


def _select_alpha(
    Z: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alphas: list[float],
    task: str,
) -> float:
    """Pick ridge alpha by grouped inner CV on the training subjects."""
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        return alphas[len(alphas) // 2]
    gkf = GroupKFold(n_splits=n_splits)
    best, best_score = alphas[0], -np.inf
    for a in alphas:
        scores = []
        for tr, va in gkf.split(Z, y, groups):
            sc = StandardScaler().fit(Z[tr])
            model = Ridge(alpha=a).fit(sc.transform(Z[tr]), y[tr])
            pred = model.predict(sc.transform(Z[va]))
            if task == "regression":
                scores.append(regression_metrics(y[va], pred)["spearman"])
            else:
                if len(np.unique(y[va])) < 2:
                    continue
                scores.append(classification_metrics(y[va], pred)["auc"])
        s = float(np.nanmean(scores)) if scores else -np.inf
        if s > best_score:
            best, best_score = a, s
    return best


def ridge_subject(
    feats: dict[str, np.ndarray],
    y: np.ndarray,
    train_subjects: list[str],
    test_subjects: list[str],
    alphas: list[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    with_std: bool = False,
    task: str = "regression",
    seed: int = 0,
    return_model: bool = False,
):
    Ztr = subject_pool(feats, train_subjects, with_std)
    Zte = subject_pool(feats, test_subjects, with_std)
    ytr = np.array([y[s] for s in train_subjects], float)
    groups = np.arange(len(train_subjects))
    scaler = StandardScaler().fit(Ztr)
    Ztr_s, Zte_s = scaler.transform(Ztr), scaler.transform(Zte)
    if task == "regression":
        alpha = _select_alpha(Ztr_s, ytr, groups, list(alphas), task)
        model = Ridge(alpha=alpha).fit(Ztr_s, ytr)
        pred = model.predict(Zte_s)
        if return_model:
            return pred, {"model": model, "scaler": scaler, "alpha": alpha, "with_std": with_std}
        return pred
    # classification: logistic regression with inner C selection is unstable on
    # 40 subjects; use a fixed, weakly regularised model.
    model = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")
    model.fit(Ztr_s, ytr.astype(int))
    pred = model.predict_proba(Zte_s)[:, 1]
    if return_model:
        return pred, {"model": model, "scaler": scaler, "with_std": with_std}
    return pred


def pls_subject(
    feats: dict[str, np.ndarray],
    y: np.ndarray,
    train_subjects: list[str],
    test_subjects: list[str],
    max_components: int = 8,
    with_std: bool = False,
) -> np.ndarray:
    """Partial least squares on subject-pooled features; components chosen by
    grouped inner CV (well suited to p >> n small samples)."""
    Ztr = subject_pool(feats, train_subjects, with_std)
    Zte = subject_pool(feats, test_subjects, with_std)
    ytr = np.array([y[s] for s in train_subjects], float)
    Ztr, Zte = _standardise(Ztr, Zte)
    n_splits = min(5, len(train_subjects))
    best_n, best_score = 1, -np.inf
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        for n in range(1, min(max_components, len(train_subjects) // 4) + 1):
            scores = []
            for tr, va in gkf.split(Ztr, ytr, np.arange(len(train_subjects))):
                if len(tr) <= n + 2:
                    continue
                m = PLSRegression(n_components=n, scale=False).fit(Ztr[tr], ytr[tr].reshape(-1, 1))
                p = m.predict(Ztr[va]).ravel()
                scores.append(regression_metrics(ytr[va], p)["spearman"])
            s = float(np.nanmean(scores)) if scores else -np.inf
            if s > best_score:
                best_n, best_score = n, s
    model = PLSRegression(n_components=best_n, scale=False).fit(Ztr, ytr.reshape(-1, 1))
    return model.predict(Zte).ravel()


def svr_subject(
    feats: dict[str, np.ndarray],
    y: np.ndarray,
    train_subjects: list[str],
    test_subjects: list[str],
    with_std: bool = False,
) -> np.ndarray:
    Ztr = subject_pool(feats, train_subjects, with_std)
    Zte = subject_pool(feats, test_subjects, with_std)
    ytr = np.array([y[s] for s in train_subjects], float)
    Ztr, Zte = _standardise(Ztr, Zte)
    best_c, best_score = 1.0, -np.inf
    gkf = GroupKFold(n_splits=min(5, len(train_subjects)))
    for c in (0.1, 1.0, 10.0):
        scores = []
        for tr, va in gkf.split(Ztr, ytr, np.arange(len(train_subjects))):
            m = SVR(C=c, kernel="rbf", gamma="scale").fit(Ztr[tr], ytr[tr])
            scores.append(regression_metrics(ytr[va], m.predict(Ztr[va]))["spearman"])
        s = float(np.nanmean(scores))
        if s > best_score:
            best_c, best_score = c, s
    return SVR(C=best_c, kernel="rbf", gamma="scale").fit(Ztr, ytr).predict(Zte)


def ridge_window(
    feats: dict[str, np.ndarray],
    y: np.ndarray,
    train_subjects: list[str],
    test_subjects: list[str],
    alphas: list[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    task: str = "regression",
) -> np.ndarray:
    Xtr, _ = array_pool(feats, train_subjects)
    Xte, _ = array_pool(feats, test_subjects)
    ytr = np.concatenate([np.full(len(feats[s]), y[s]) for s in train_subjects])
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    if task == "regression":
        model = Ridge(alpha=10.0).fit(Xtr, ytr)
        p = model.predict(Xte)
    else:
        model = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
    # aggregate to subject level
    out = []
    i = 0
    for s in test_subjects:
        n = len(feats[s])
        out.append(float(np.mean(p[i : i + n])))
        i += n
    return np.asarray(out)


def ranking_loss(pred: torch.Tensor, y: torch.Tensor, margin: float = 0.1) -> torch.Tensor:
    d = pred[:, None] - pred[None, :]
    s = torch.sign(y[:, None] - y[None, :])
    mask = s != 0
    if not mask.any():
        return pred.new_zeros(())
    return F.relu(margin - d * s)[mask].mean()


def _pearson_loss(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p = pred - pred.mean()
    q = y - y.mean()
    return 1 - (p * q).sum() / (p.norm() * q.norm() + 1e-8)


def finetune_deep(
    encoder: torch.nn.Module,
    cache: WindowCache,
    train_subjects: list[str],
    val_subjects: list[str],
    test_subjects: list[str],
    y: dict[str, float],
    norm: str,
    stats,
    device: torch.device,
    task: str = "regression",
    cfg: dict | None = None,
    seed: int = 0,
    scale: float = 50.0,
    save_path: str | Path | None = None,
    enc_cfg: dict | None = None,
    label_threshold: float | None = None,
    block: str = "all",
    log=print,
) -> tuple[np.ndarray, dict]:
    cfg = cfg or {}
    torch.manual_seed(seed)
    np.random.seed(seed)

    def pack(subjects):
        xs, ys, ss = [], [], []
        for i, s in enumerate(subjects):
            x = normalise(cache.x[s], norm, stats.get(s) if stats else None, scale)
            xs.append(x)
            ys.append(np.full(len(x), y[s], dtype=np.float32))
            ss.append(np.full(len(x), i, dtype=np.int64))
        return (
            torch.from_numpy(np.concatenate(xs)),
            torch.from_numpy(np.concatenate(ys)),
            torch.from_numpy(np.concatenate(ss)),
        )

    Xtr, Ytr, _ = pack(train_subjects)
    Xva, Yva, _ = pack(val_subjects)
    Xte, _, _ = pack(test_subjects)

    y_mean = float(Ytr.mean())
    y_std = float(Ytr.std() + 1e-6)
    if task == "regression":
        Ytr_n = (Ytr - y_mean) / y_std
        Yva_n = (Yva - y_mean) / y_std
    else:
        Ytr_n, Yva_n = Ytr, Yva

    dl = DataLoader(
        TensorDataset(Xtr, Ytr_n),
        batch_size=cfg.get("batch_size", 128),
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    n_val_sub = len(val_subjects)
    val_start = 0
    head = (
        RegressionHead(encoder.d if hasattr(encoder, "d") else 128)
        if task == "regression"
        else ClassificationHead(encoder.d if hasattr(encoder, "d") else 128)
    ).to(device)

    params = list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.get("lr", 2e-4), weight_decay=cfg.get("wd", 1e-4))
    epochs = cfg.get("epochs", 30)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score, best_loss, best_state, best_epoch = -np.inf, np.inf, None, -1
    for epoch in range(epochs):
        encoder.train()
        head.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                pooled, _ = encoder(xb)
                pred = head(pooled.float())
                if task == "regression":
                    loss = F.mse_loss(pred, yb)
                    loss = loss + cfg.get("w_corr", 0.1) * _pearson_loss(pred, yb)
                    loss = loss + cfg.get("w_rank", 0.05) * ranking_loss(pred, yb)
                else:
                    pos = yb.mean().clamp(0.01, 0.99)
                    loss = F.binary_cross_entropy_with_logits(pred, yb, pos_weight=(1 - pos) / pos)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        # Subject-level validation metric.
        encoder.eval()
        head.eval()
        pv = []
        with torch.no_grad():
            for i in range(0, len(Xva), 512):
                pooled, _ = encoder(Xva[i : i + 512].to(device))
                out = head(pooled.float())
                pv.append(out.float().cpu().numpy())
        pv_raw = np.concatenate(pv)
        if task == "regression":
            pv_n = torch.from_numpy(pv_raw).float()
            yv_n = Yva_n.float()
            val_loss = float(
                F.mse_loss(pv_n, yv_n)
                + cfg.get("w_corr", 0.1) * _pearson_loss(pv_n, yv_n)
                + cfg.get("w_rank", 0.05) * ranking_loss(pv_n, yv_n)
            )
            pv = pv_raw * y_std + y_mean
            yv = Yva.numpy()
        else:
            logits = torch.from_numpy(pv_raw).float()
            val_loss = float(F.binary_cross_entropy_with_logits(logits, Yva_n.float()))
            pv = 1 / (1 + np.exp(-pv_raw))
            yv = Yva.numpy().astype(int)

        subj_pred, subj_y = [], []
        i = 0
        for s in val_subjects:
            n = len(cache.x[s])
            subj_pred.append(float(np.mean(pv[i : i + n])))
            subj_y.append(float(y[s]))
            i += n
        if task == "regression":
            score = regression_metrics(np.array(subj_y), np.array(subj_pred))["spearman"]
        else:
            score = classification_metrics(np.array(subj_y, int), np.array(subj_pred))["auc"]
        if val_loss < best_loss:
            best_loss = val_loss
            best_score = score
            best_epoch = epoch
            best_state = {
                "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            }
        if epoch % 5 == 0 or epoch == epochs - 1:
            log(f"    epoch {epoch:3d} val_loss={val_loss:.4f} val_rho/auc={score:.3f} best={best_score:.3f}")

    if best_state is not None:
        encoder.load_state_dict(best_state["encoder"])
        head.load_state_dict(best_state["head"])

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    encoder.eval()
    head.eval()
    pt = []
    with torch.no_grad():
        for i in range(0, len(Xte), 512):
            pooled, _ = encoder(Xte[i : i + 512].to(device))
            out = head(pooled.float())
            pt.append(out.float().cpu().numpy())
    pt = np.concatenate(pt)
    if task == "regression":
        pt = pt * y_std + y_mean
    else:
        pt = 1 / (1 + np.exp(-pt))
    preds, i = [], 0
    for s in test_subjects:
        n = len(cache.x[s])
        preds.append(float(np.mean(pt[i : i + n])))
        i += n

    if save_path is not None:
        import json as _json

        torch.save(
            {
                "encoder": encoder.state_dict(),
                "head": head.state_dict(),
                "task": task,
                "y_mean": y_mean,
                "y_std": y_std,
                "norm": norm,
                "scale": scale,
                "enc_cfg": enc_cfg or {},
                "label_threshold": label_threshold,
                "block": block,
                "ch_names": cache.ch_names,
                "train_subjects": train_subjects,
                "best_epoch": best_epoch,
            },
            save_path,
        )
        with open(Path(save_path).with_suffix(".json"), "w", encoding="utf-8") as f:
            _json.dump(
                {"best_epoch": best_epoch, "best_val_score": best_score, "task": task,
                 "y_mean": y_mean, "y_std": y_std},
                f,
                indent=2,
            )
    return np.asarray(preds), {"best_epoch": best_epoch, "best_val_score": best_score}
