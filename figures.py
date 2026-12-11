# -*- coding: utf-8 -*-
"""Рисунки для звіту: криві навчання, F1 по класах, приклади карт значущості."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

MAP_TITLES = dict(grad_cam="Градієнтна (Grad-CAM)", occlusion="Пертурбаційна (оклюзія)",
                  feature="Ознакова (прототипи)", combined="Узгоджена значущість")


def plot_training_curves(hist_base, hist_meth, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot([h["epoch"] for h in hist_base], [h["val_mAP"] for h in hist_base], "o-", label="Базова лінія")
    ax[0].plot([h["epoch"] for h in hist_meth], [h["val_mAP"] for h in hist_meth], "s-", label="З регуляризацією значущістю")
    ax[0].set_xlabel("Епоха"); ax[0].set_ylabel("mAP (валідація)"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot([h["epoch"] for h in hist_meth], [h["loss_cls"] for h in hist_meth], "o-", label="L_cls (метод)")
    ax[1].plot([h["epoch"] for h in hist_meth], [h["loss_sig"] for h in hist_meth], "s-", label="L_sig (метод)")
    ax[1].plot([h["epoch"] for h in hist_base], [h["loss_cls"] for h in hist_base], "^--", label="L_cls (базова)")
    ax[1].set_xlabel("Епоха"); ax[1].set_ylabel("Втрати"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_per_class(classes, f1_base, f1_meth, path, ylabel="F1"):
    x = np.arange(len(classes)); w = 0.38
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.bar(x - w / 2, f1_base, w, label="Базова лінія")
    ax.bar(x + w / 2, f1_meth, w, label="З регуляризацією значущістю")
    ax.set_xticks(x); ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(ylabel); ax.set_ylim(0, 1.05); ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_examples(examples, ds, classes, path, title):
    """Кожен рядок: зображення з рамками + 4 карти значущості для одного присутнього класу."""
    if not examples:
        return
    keys = ["grad_cam", "occlusion", "feature", "combined"]
    n = len(examples)
    fig, axes = plt.subplots(n, 5, figsize=(16, 2.2 * n))
    axes = np.atleast_2d(axes)
    for r, ex in enumerate(examples):
        i, c = ex["index"], ex["cls"]
        img = ds.imgs[i]
        axes[r, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        for (cc, x, y, w, h) in ds.scaled_boxes(i):
            axes[r, 0].add_patch(patches.Rectangle((x, y), w, h, fill=False,
                                                   edgecolor="lime" if cc == c else "yellow", linewidth=1.2))
        axes[r, 0].set_title(f"{classes[c]}", fontsize=9)
        for k, key in enumerate(keys, start=1):
            m = ex["maps"][key]
            axes[r, k].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[r, k].imshow(np.kron(m / (m.max() + 1e-8), np.ones((img.shape[0] // m.shape[0], img.shape[1] // m.shape[1]))),
                              cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[r, k].set_title(MAP_TITLES[key], fontsize=9)
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
