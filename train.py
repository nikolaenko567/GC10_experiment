# -*- coding: utf-8 -*-
"""Навчання багатозначного класифікатора з (опційною) регуляризацією значущістю областей."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from data import labels_matrix

EPS = 1e-8


def significance_loss(cam, mask, labels):
    """L_sig = 1 - (маса CAM усередині рамок класу / повна маса CAM), усереднено по присутніх класах.
    cam, mask: B x C x h x w; labels: B x C."""
    cam = F.relu(cam)
    inside = (cam * mask).sum((2, 3))
    total = cam.sum((2, 3)) + EPS
    ratio = inside / total
    pos = (labels > 0) & (mask.sum((2, 3)) > 0)
    if pos.sum() == 0:
        return cam.sum() * 0.0
    return (1.0 - ratio[pos]).mean()


@torch.no_grad()
def predict(model, ds, batch_size, device):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    probs, labels = [], []
    for x, y, _, _ in loader:
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits, _ = model(x.to(device))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def mean_ap(probs, labels):
    aps = []
    for c in range(labels.shape[1]):
        if labels[:, c].sum() > 0:
            aps.append(average_precision_score(labels[:, c], probs[:, c]))
    return float(np.mean(aps)) if aps else float("nan")


def tune_thresholds(probs, labels):
    """Порогове значення для кожного класу, що максимізує F1 на валідації."""
    grid = np.arange(0.05, 0.96, 0.05)
    thr = np.full(labels.shape[1], 0.5)
    for c in range(labels.shape[1]):
        if labels[:, c].sum() == 0:
            continue
        best, best_t = -1.0, 0.5
        for t in grid:
            f = f1_score(labels[:, c], probs[:, c] >= t, zero_division=0)
            if f > best:
                best, best_t = f, t
        thr[c] = best_t
    return thr


def classification_metrics(probs, labels, thr=None, class_names=None):
    thr = np.full(labels.shape[1], 0.5) if thr is None else thr
    pred = (probs >= thr[None, :]).astype(int)
    per_class = {}
    for c in range(labels.shape[1]):
        name = class_names[c] if class_names else str(c)
        per_class[name] = dict(
            ap=float(average_precision_score(labels[:, c], probs[:, c])) if labels[:, c].sum() > 0 else float("nan"),
            f1=float(f1_score(labels[:, c], pred[:, c], zero_division=0)),
            precision=float(precision_score(labels[:, c], pred[:, c], zero_division=0)),
            recall=float(recall_score(labels[:, c], pred[:, c], zero_division=0)),
            support=int(labels[:, c].sum()),
        )
    return dict(
        mAP=mean_ap(probs, labels),
        macro_f1=float(f1_score(labels, pred, average="macro", zero_division=0)),
        micro_f1=float(f1_score(labels, pred, average="micro", zero_division=0)),
        exact_match=float((pred == labels).all(1).mean()),
        per_class=per_class,
        thresholds=[float(t) for t in thr],
    )


def train_model(model, train_ds, val_ds, cfg, lam, device, log=print):
    """Навчає модель; lam = 0 -> базова лінія (тільки BCE), lam > 0 -> BCE + lam * L_sig.
    Повертає модель з найкращими за val mAP вагами та історію."""
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0, drop_last=False)
    # pos_weight з міток (обмежено [1, 5], щоб рідкісні класи не домінували)
    y_all = labels_matrix(train_ds.records, train_ds.n_classes)
    pos = y_all.sum(0)
    neg = len(y_all) - pos
    pos_weight = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1.0, 5.0), dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    total_steps = cfg["epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total_steps, pct_start=0.15)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    best_map, best_state, history = -1.0, None, []
    t0 = time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        run_cls, run_sig, n = 0.0, 0.0, 0
        for x, y, mask, _ in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits, feats = model(x)
            logits = logits.float()
            l_cls = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            if lam > 0:
                cam = model.cam(feats.float())
                l_sig = significance_loss(cam, mask, y)
            else:
                l_sig = torch.zeros((), device=device)
            loss = l_cls + lam * l_sig
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_cls += l_cls.item() * x.shape[0]
            run_sig += l_sig.item() * x.shape[0]
            n += x.shape[0]
        p, l = predict(model, val_ds, cfg["batch_size"], device)
        val_map = mean_ap(p, l)
        history.append(dict(epoch=epoch + 1, loss_cls=run_cls / n, loss_sig=run_sig / n, val_mAP=val_map,
                            time=time.time() - t0))
        log(f"    епоха {epoch + 1:2d}/{cfg['epochs']}  L_cls={run_cls / n:.4f}  L_sig={run_sig / n:.4f}  "
            f"val mAP={val_map:.4f}  ({time.time() - t0:.0f} с)")
        if val_map > best_map:
            best_map = val_map
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    return model, history
