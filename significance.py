# -*- coding: utf-8 -*-
"""
Метод оцінювання значущості локальних областей зображення.

Зображення ділиться на сітку комірок (grid = gh x gw). Для кожного класу c та кожної комірки
обчислюються три незалежні оцінки значущості:
  1) градієнтна  S_grad - Grad-CAM за останньою картою ознак;
  2) пертурбаційна S_occ - падіння ймовірності класу при закритті (оклюзії) комірки;
  3) ознакова    S_feat - наскільки ознаки комірки ближчі до прототипу класу c,
                          ніж до прототипу бездефектної поверхні.
Кожна карта нормується у [0, 1]; узгоджена значущість S = (S_grad * S_occ * S_feat)^(1/3)
(геометричне середнє: область значуща лише тоді, коли всі три оцінки збігаються),
а розбіжність D = std(S_grad, S_occ, S_feat) слугує мірою ненадійності.

Якість карт перевіряється за розміткою GC10-DET (рамки дефектів):
  - energy_in_box - частка маси карти всередині рамок класу;
  - pointing_game - чи потрапляє максимум карти у рамку.
"""
import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-8


def pool_to_grid(x, grid):
    """B x C x h x w -> B x C x gh x gw (усереднення)."""
    return F.adaptive_avg_pool2d(x, grid)


def normalize_maps(m):
    """Нормування кожної карти (image, class) у [0, 1] за максимумом."""
    m = m.clamp(min=0)
    mx = m.amax(dim=(-2, -1), keepdim=True)
    return m / (mx + EPS)


@torch.no_grad()
def predict_probs(model, x):
    logits, feats = model(x)
    return torch.sigmoid(logits), feats


def grad_cam(model, x, grid):
    """Grad-CAM для всіх класів: B x C x gh x gw (на сітці grid)."""
    model.eval()
    x = x.detach().requires_grad_(False)
    logits, feats = model(x)
    cams = []
    for c in range(model.n_classes):
        grads = torch.autograd.grad(logits[:, c].sum(), feats, retain_graph=(c < model.n_classes - 1))[0]
        w = grads.mean((2, 3), keepdim=True)                   # B x K x 1 x 1
        cam = F.relu((w * feats).sum(1, keepdim=True))         # B x 1 x h x w
        cams.append(cam)
    cams = torch.cat(cams, 1)                                  # B x C x h x w
    return pool_to_grid(cams, grid).detach()


@torch.no_grad()
def occlusion(model, x, grid, batch_cells=64, fill=None):
    """Пертурбаційна оцінка: Δp_c = p_c(x) - p_c(x з закритою коміркою), relu. B x C x gh x gw."""
    model.eval()
    B, _, H, W = x.shape
    gh, gw = grid
    ch, cw = H / gh, W / gw
    p0, _ = predict_probs(model, x)                             # B x C
    out = torch.zeros(B, model.n_classes, gh, gw, device=x.device)
    cells = [(r, c) for r in range(gh) for c in range(gw)]
    for b in range(B):
        xb = x[b:b + 1]
        fill_val = xb.mean() if fill is None else fill
        for s in range(0, len(cells), batch_cells):
            chunk = cells[s:s + batch_cells]
            xo = xb.repeat(len(chunk), 1, 1, 1)
            for k, (r, c) in enumerate(chunk):
                r0, r1 = int(round(r * ch)), int(round((r + 1) * ch))
                c0, c1 = int(round(c * cw)), int(round((c + 1) * cw))
                xo[k, :, r0:r1, c0:c1] = fill_val
            po, _ = predict_probs(model, xo)                     # n x C
            drop = F.relu(p0[b:b + 1] - po)                      # n x C
            for k, (r, c) in enumerate(chunk):
                out[b, :, r, c] = drop[k]
    return out


@torch.no_grad()
def compute_prototypes(model, loader, grid, device):
    """Прототипи ознак: для кожного класу - середній нормований вектор ознак комірок усередині рамок,
    для 'норми' - комірок поза будь-якими рамками. Повертає (protos C x K, proto_normal K)."""
    model.eval()
    C = model.n_classes
    sum_c, cnt_c = None, torch.zeros(C, device=device)
    sum_n, cnt_n = None, torch.tensor(0.0, device=device)
    for x, y, mask, _ in loader:
        x, mask = x.to(device), mask.to(device)
        _, feats = model(x)
        f = pool_to_grid(feats, grid)                            # B x K x gh x gw
        f = F.normalize(f, dim=1)
        if sum_c is None:
            K = f.shape[1]
            sum_c = torch.zeros(C, K, device=device)
            sum_n = torch.zeros(K, device=device)
        m = pool_to_grid(mask, grid).gt(0).float()               # B x C x gh x gw
        sum_c += torch.einsum("bkhw,bchw->ck", f, m)
        cnt_c += m.sum((0, 2, 3))
        normal = (m.sum(1, keepdim=True) == 0).float()           # B x 1 x gh x gw
        sum_n += torch.einsum("bkhw,bchw->k", f, normal)
        cnt_n += normal.sum()
    protos = F.normalize(sum_c / (cnt_c[:, None] + EPS), dim=1)
    proto_n = F.normalize(sum_n / (cnt_n + EPS), dim=0)
    return protos, proto_n


@torch.no_grad()
def feature_scores(feats, grid, protos, proto_n):
    """Ознакова оцінка: relu(cos(f, proto_c) - cos(f, proto_normal)). B x C x gh x gw."""
    f = F.normalize(pool_to_grid(feats, grid), dim=1)            # B x K x gh x gw
    sim_c = torch.einsum("bkhw,ck->bchw", f, protos)
    sim_n = torch.einsum("bkhw,k->bhw", f, proto_n).unsqueeze(1)
    return F.relu(sim_c - sim_n)


def combine(s_grad, s_occ, s_feat):
    """Узгоджена значущість (геометричне середнє) і розбіжність оцінок."""
    a, b, c = normalize_maps(s_grad), normalize_maps(s_occ), normalize_maps(s_feat)
    combined = (a * b * c + EPS).pow(1.0 / 3.0)
    disagreement = torch.stack([a, b, c], 0).std(0)
    return combined, disagreement


def localization_metrics(smap, mask, labels):
    """smap, mask: B x C x gh x gw; labels: B x C. Метрики лише для присутніх класів (labels==1).
    Повертає список (energy_in_box, pointing_hit) по парах (зображення, клас)."""
    res = []
    B, C = labels.shape
    for b in range(B):
        for c in range(C):
            if labels[b, c] <= 0 or mask[b, c].sum() == 0:
                continue
            s = smap[b, c].clamp(min=0)
            total = s.sum().item()
            energy = (s * mask[b, c]).sum().item() / (total + EPS) if total > 0 else 0.0
            idx = int(torch.argmax(s.flatten()).item())
            hit = float(mask[b, c].flatten()[idx].item() > 0) if total > 0 else 0.0
            res.append((energy, hit, c))
    return res


def summarize_loc(results):
    """Середні energy_in_box / pointing_game загалом і по класах."""
    if not results:
        return dict(energy_in_box=float("nan"), pointing_game=float("nan"), n=0, per_class={})
    arr = np.array([(e, h) for e, h, _ in results])
    per = {}
    for c in sorted(set(r[2] for r in results)):
        sub = np.array([(e, h) for e, h, cc in results if cc == c])
        per[int(c)] = dict(energy_in_box=float(sub[:, 0].mean()), pointing_game=float(sub[:, 1].mean()), n=int(len(sub)))
    return dict(energy_in_box=float(arr[:, 0].mean()), pointing_game=float(arr[:, 1].mean()), n=int(len(arr)), per_class=per)


def evaluate_significance(model, loader, grid, protos, proto_n, device, max_images=None, keep_examples=0):
    """Обчислює всі карти на тестовій вибірці і повертає метрики локалізації для кожної з них,
    середню розбіжність та кілька прикладів для рисунків."""
    model.eval()
    acc = {k: [] for k in ("grad_cam", "occlusion", "feature", "combined")}
    disagreements = []
    examples = []
    seen = 0
    for x, y, mask, idx in loader:
        if max_images is not None and seen >= max_images:
            break
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        mask_g = pool_to_grid(mask, grid).gt(0).float()
        s_grad = grad_cam(model, x, grid)
        with torch.no_grad():
            _, feats = model(x)
            s_feat = feature_scores(feats, grid, protos, proto_n)
            s_occ = occlusion(model, x, grid)
            s_comb, dis = combine(s_grad, s_occ, s_feat)
        maps = dict(grad_cam=s_grad, occlusion=s_occ, feature=s_feat, combined=s_comb)
        for k, m in maps.items():
            acc[k] += localization_metrics(m, mask_g, y)
        pos = y > 0
        if pos.any():
            disagreements.append(dis[pos].mean().item())
        if len(examples) < keep_examples:
            for b in range(x.shape[0]):
                if len(examples) >= keep_examples:
                    break
                cls = torch.where(y[b] > 0)[0]
                if len(cls) == 0:
                    continue
                c = int(cls[0].item())
                examples.append(dict(index=int(idx[b].item()), cls=c,
                                     maps={k: m[b, c].cpu().numpy() for k, m in maps.items()},
                                     mask=mask_g[b, c].cpu().numpy()))
        seen += x.shape[0]
    summary = {k: summarize_loc(v) for k, v in acc.items()}
    summary["mean_disagreement"] = float(np.mean(disagreements)) if disagreements else float("nan")
    return summary, examples
