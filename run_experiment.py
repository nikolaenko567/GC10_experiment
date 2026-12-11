# -*- coding: utf-8 -*-
"""
Експеримент: перевірка гіпотези про підвищення точності розпізнавання дефектів металу (GC10-DET)
за рахунок оцінювання значущості локальних областей зображення.

Порівнюються дві однакові мережі (ResNet-18, багатозначна класифікація):
  baseline - тільки BCE;
  method   - BCE + lambda * L_sig (значущість областей має концентруватись у рамках дефектів).
Для обох моделей будуються три карти значущості (градієнтна, пертурбаційна, ознакова) та їх
узгодження; якість карт перевіряється за рамками розмітки.

Запуск:  python run_experiment.py --preset colab      (GPU, ~30-40 хв на T4)
         python run_experiment.py --preset laptop     (CPU, скорочений)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data import (CLASS_NAMES_UA, GC10Dataset, build_cache, ensure_dataset, labels_matrix, parse_coco,
                  split_train_val)
from figures import plot_examples, plot_per_class, plot_training_curves
from model import SigNet
from significance import compute_prototypes, evaluate_significance
from train import classification_metrics, predict, train_model, tune_thresholds

PRESETS = {
    # GPU (Colab T4): 3 запуски з різними seed, повна оцінка значущості
    "colab": dict(img=(512, 256), epochs=12, batch_size=32, lr=3e-4, seeds=[0, 1, 2], lambda_sig=1.0,
                  grid=(8, 16), sig_max_images=None, examples=6, pretrained=True),
    # CPU-ноутбук: 1 запуск, менший кадр, менше епох, оцінка значущості на частині тесту
    "laptop": dict(img=(384, 192), epochs=6, batch_size=16, lr=3e-4, seeds=[0], lambda_sig=1.0,
                   grid=(6, 12), sig_max_images=100, examples=6, pretrained=True),
    # Перевірка працездатності коду на кількох зображеннях
    "smoke": dict(img=(256, 128), epochs=2, batch_size=8, lr=1e-3, seeds=[0], lambda_sig=1.0,
                  grid=(4, 8), sig_max_images=8, examples=3, pretrained=False, max_train=32, max_test=8),
}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def fmt(v, d=3):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def mean_std(vals):
    vals = [v for v in vals if v is not None and not np.isnan(v)]
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="colab", choices=list(PRESETS))
    ap.add_argument("--data_root", default="data/gc10-det")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--lambda_sig", type=float)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--img", type=int, nargs=2, metavar=("W", "H"))
    ap.add_argument("--save_models", action="store_true")
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    for k in ("epochs", "seeds", "lambda_sig", "batch_size"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.img:
        cfg["img"] = tuple(args.img)
    cfg["preset"] = args.preset
    W, H = cfg["img"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True); log_lines.append(s)

    log(f"Пристрій: {device}  | пресет: {args.preset} | кадр {W}x{H} | епох {cfg['epochs']} | seeds {cfg['seeds']} "
        f"| lambda_sig {cfg['lambda_sig']}")
    t_start = time.time()

    # ---------- дані ----------
    root = ensure_dataset(args.data_root)
    classes, train_rec = parse_coco(root / "train" / "_annotations.coco.json")
    _, test_rec = parse_coco(root / "test" / "_annotations.coco.json", classes)
    if cfg.get("max_train"):
        train_rec = train_rec[:cfg["max_train"]]; test_rec = test_rec[:cfg["max_test"]]
    C = len(classes)
    y_tr, y_te = labels_matrix(train_rec, C), labels_matrix(test_rec, C)
    log(f"Класи ({C}): " + ", ".join(f"{c} ({CLASS_NAMES_UA.get(c, c)})" for c in classes))
    log("Зображень у train/test з класом: " + ", ".join(f"{classes[i]}={int(y_tr[:, i].sum())}/{int(y_te[:, i].sum())}" for i in range(C)))
    log(f"Усього train={len(train_rec)}, test={len(test_rec)}; зображень з >1 дефектом у train: {int((y_tr.sum(1) > 1).sum())}")
    log("Підготовка кешу зображень...")
    cache_dir = root / "cache"
    tr_imgs = build_cache(train_rec, (W, H), cache_dir / f"train_{W}x{H}.npy")
    te_imgs = build_cache(test_rec, (W, H), cache_dir / f"test_{W}x{H}.npy")
    tr_idx, va_idx = split_train_val(train_rec, C, 0.15, seed=0)
    grid_feat = SigNet.grid_size(H, W)
    grid_sig = tuple(cfg["grid"])
    ds_train = GC10Dataset(tr_imgs[tr_idx], [train_rec[i] for i in tr_idx], C, grid_feat, augment=True)
    ds_train_eval = GC10Dataset(tr_imgs[tr_idx], [train_rec[i] for i in tr_idx], C, grid_feat, augment=False)
    ds_val = GC10Dataset(tr_imgs[va_idx], [train_rec[i] for i in va_idx], C, grid_feat, augment=False)
    ds_test = GC10Dataset(te_imgs, test_rec, C, grid_feat, augment=False)
    log(f"Поділ: train={len(ds_train)}, val={len(ds_val)}, test={len(ds_test)}; сітка ознак {grid_feat}, сітка значущості {grid_sig}")

    results = dict(config={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                   classes=classes, device=str(device), runs={})
    examples_store = {}
    histories = {}

    # ---------- навчання і оцінка ----------
    for seed in cfg["seeds"]:
        for variant, lam in (("baseline", 0.0), ("method", cfg["lambda_sig"])):
            log(f"\n=== seed {seed} | {variant} (lambda_sig={lam}) ===")
            set_seed(seed)
            model = SigNet(C, pretrained=cfg["pretrained"]).to(device)
            t0 = time.time()
            model, hist = train_model(model, ds_train, ds_val, cfg, lam, device, log)
            train_time = time.time() - t0
            p_val, l_val = predict(model, ds_val, cfg["batch_size"], device)
            thr = tune_thresholds(p_val, l_val)
            p_te, l_te = predict(model, ds_test, cfg["batch_size"], device)
            m05 = classification_metrics(p_te, l_te, None, classes)
            mthr = classification_metrics(p_te, l_te, thr, classes)
            log(f"  TEST: mAP={m05['mAP']:.4f}  macro-F1@0.5={m05['macro_f1']:.4f}  macro-F1@val-thr={mthr['macro_f1']:.4f}  "
                f"micro-F1@val-thr={mthr['micro_f1']:.4f}  (навчання {train_time:.0f} с)")
            log("  Оцінювання значущості областей (3 карти + узгодження)...")
            t0 = time.time()
            loader_tr = DataLoader(ds_train_eval, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
            protos, proto_n = compute_prototypes(model, loader_tr, grid_sig, device)
            loader_te = DataLoader(ds_test, batch_size=min(8, cfg["batch_size"]), shuffle=False, num_workers=0)
            sig, examples = evaluate_significance(model, loader_te, grid_sig, protos, proto_n, device,
                                                  max_images=cfg["sig_max_images"], keep_examples=cfg["examples"])
            log("  " + "  ".join(f"{k}: E_box={sig[k]['energy_in_box']:.3f}, PG={sig[k]['pointing_game']:.3f}"
                                 for k in ("grad_cam", "occlusion", "feature", "combined"))
                + f"  | розбіжність={sig['mean_disagreement']:.3f}  ({time.time() - t0:.0f} с)")
            results["runs"][f"{variant}_seed{seed}"] = dict(
                variant=variant, seed=seed, lambda_sig=lam, train_time_s=train_time, history=hist,
                test_at_0_5=m05, test_at_val_thr=mthr, significance=sig)
            examples_store[variant] = examples
            histories[(variant, seed)] = hist
            if args.save_models:
                (out / "models").mkdir(exist_ok=True)
                torch.save(model.state_dict(), out / "models" / f"{variant}_seed{seed}.pt")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---------- зведення ----------
    def agg(variant, getter):
        return mean_std([getter(r) for r in results["runs"].values() if r["variant"] == variant])

    rows = []
    summary = dict()
    for name, getter in (("mAP", lambda r: r["test_at_0_5"]["mAP"]),
                         ("macro-F1 @0.5", lambda r: r["test_at_0_5"]["macro_f1"]),
                         ("macro-F1 @val-thr", lambda r: r["test_at_val_thr"]["macro_f1"]),
                         ("micro-F1 @val-thr", lambda r: r["test_at_val_thr"]["micro_f1"]),
                         ("exact match @val-thr", lambda r: r["test_at_val_thr"]["exact_match"])):
        b, m = agg("baseline", getter), agg("method", getter)
        summary[name] = dict(baseline=b, method=m, delta=m[0] - b[0])
        rows.append((name, b, m))
    loc = dict()
    for variant in ("baseline", "method"):
        loc[variant] = {}
        for k in ("grad_cam", "occlusion", "feature", "combined"):
            loc[variant][k] = dict(energy_in_box=agg(variant, lambda r: r["significance"][k]["energy_in_box"]),
                                   pointing_game=agg(variant, lambda r: r["significance"][k]["pointing_game"]))
        loc[variant]["disagreement"] = agg(variant, lambda r: r["significance"]["mean_disagreement"])
    per_class = {}
    for c in classes:
        per_class[c] = {}
        for variant in ("baseline", "method"):
            per_class[c][variant] = dict(
                f1=agg(variant, lambda r: r["test_at_val_thr"]["per_class"][c]["f1"]),
                ap=agg(variant, lambda r: r["test_at_0_5"]["per_class"][c]["ap"]),
                recall=agg(variant, lambda r: r["test_at_val_thr"]["per_class"][c]["recall"]))
    results["summary"] = dict(classification=summary, localization=loc, per_class=per_class,
                              total_time_s=time.time() - t_start)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- рисунки ----------
    s0 = cfg["seeds"][0]
    plot_training_curves(histories[("baseline", s0)], histories[("method", s0)], out / "figures" / "training_curves.png")
    plot_per_class(classes, [per_class[c]["baseline"]["f1"][0] for c in classes],
                   [per_class[c]["method"]["f1"][0] for c in classes], out / "figures" / "per_class_f1.png")
    plot_per_class(classes, [per_class[c]["baseline"]["ap"][0] for c in classes],
                   [per_class[c]["method"]["ap"][0] for c in classes], out / "figures" / "per_class_ap.png", ylabel="AP")
    for variant, title in (("baseline", "Базова лінія"), ("method", "Модель з регуляризацією значущістю")):
        plot_examples(examples_store.get(variant, []), ds_test, classes,
                      out / "figures" / f"significance_examples_{variant}.png", title)

    # ---------- summary.md ----------
    n_seeds = len(cfg["seeds"])
    ms = lambda t: f"{fmt(t[0])} ± {fmt(t[1])}" if n_seeds > 1 else fmt(t[0])
    L = []
    L.append("# Результати експерименту: значущість локальних областей для розпізнавання дефектів металу (GC10-DET)\n")
    L.append(f"Пристрій: {device}; пресет `{args.preset}`; кадр {W}x{H}; епох {cfg['epochs']}; запусків (seed): {n_seeds}; "
             f"lambda_sig = {cfg['lambda_sig']}; загальний час {results['summary']['total_time_s'] / 60:.1f} хв.\n")
    L.append(f"Дані: train {len(ds_train)}, val {len(ds_val)}, test {len(ds_test)} зображень; класів {C}. "
             "Багатозначна класифікація (одне зображення може містити кілька дефектів).\n")
    L.append("## 1. Точність класифікації (тестова вибірка)\n")
    L.append("| Метрика | Базова лінія | Метод (регуляризація значущістю) | Δ |")
    L.append("|---|---|---|---|")
    for name, b, m in rows:
        L.append(f"| {name} | {ms(b)} | {ms(m)} | {m[0] - b[0]:+.3f} |")
    L.append("\nmAP не залежить від порогу; пороги `val-thr` підібрано по класах на валідації.\n")
    L.append("## 2. Якість карт значущості (частка енергії у рамках дефектів E_box / pointing game PG)\n")
    L.append("| Оцінка значущості | Базова: E_box | Базова: PG | Метод: E_box | Метод: PG |")
    L.append("|---|---|---|---|---|")
    titles = dict(grad_cam="градієнтна (Grad-CAM)", occlusion="пертурбаційна (оклюзія)",
                  feature="ознакова (прототипи)", combined="**узгоджена (запропонована)**")
    for k in ("grad_cam", "occlusion", "feature", "combined"):
        L.append(f"| {titles[k]} | {ms(loc['baseline'][k]['energy_in_box'])} | {ms(loc['baseline'][k]['pointing_game'])} "
                 f"| {ms(loc['method'][k]['energy_in_box'])} | {ms(loc['method'][k]['pointing_game'])} |")
    L.append(f"\nСередня розбіжність трьох оцінок: базова {ms(loc['baseline']['disagreement'])}, метод {ms(loc['method']['disagreement'])}.\n")
    L.append("## 3. По класах (F1 за порогами з валідації; AP)\n")
    L.append("| Клас | n test | F1 базова | F1 метод | AP базова | AP метод |")
    L.append("|---|---|---|---|---|---|")
    for i, c in enumerate(classes):
        L.append(f"| {c} ({CLASS_NAMES_UA.get(c, c)}) | {int(y_te[:, i].sum())} | {ms(per_class[c]['baseline']['f1'])} | "
                 f"{ms(per_class[c]['method']['f1'])} | {ms(per_class[c]['baseline']['ap'])} | {ms(per_class[c]['method']['ap'])} |")
    L.append("\n## 4. Висновок щодо гіпотези\n")
    d_map = summary["mAP"]["delta"]; d_f1 = summary["macro-F1 @val-thr"]["delta"]
    comb_b = loc["baseline"]["combined"]["energy_in_box"][0]
    best_single_b = max(loc["baseline"][k]["energy_in_box"][0] for k in ("grad_cam", "occlusion", "feature"))
    comb_m = loc["method"]["combined"]["energy_in_box"][0]
    best_single_m = max(loc["method"][k]["energy_in_box"][0] for k in ("grad_cam", "occlusion", "feature"))
    if d_map > 0 and d_f1 > 0:
        L.append(f"- Точність: регуляризація значущістю підвищила mAP на {d_map:+.3f} і macro-F1 на {d_f1:+.3f} "
                 "— у цьому прогоні гіпотеза H1 підтверджується.")
    elif d_map > 0 or d_f1 > 0:
        L.append(f"- Точність: результат неоднозначний (ΔmAP = {d_map:+.3f}, Δmacro-F1 = {d_f1:+.3f}); "
                 "потрібно більше запусків або інший lambda_sig.")
    else:
        L.append(f"- Точність: приросту немає (ΔmAP = {d_map:+.3f}, Δmacro-F1 = {d_f1:+.3f}) — у цьому прогоні H1 не підтверджується.")
    L.append(f"- Узгоджена оцінка значущості проти найкращої одиничної: базова модель {fmt(comb_b)} проти {fmt(best_single_b)}, "
             f"модель методу {fmt(comb_m)} проти {fmt(best_single_m)} (E_box). "
             + ("Узгодження трьох оцінок концентрує значущість у рамках дефектів краще за будь-яку окрему оцінку — H2 підтверджується."
                if comb_m >= best_single_m and comb_b >= best_single_b else
                "Узгодження не перевершило найкращу окрему оцінку — H2 у цьому прогоні не підтверджується."))
    L.append(f"- Концентрація значущості у рамках після регуляризації: Grad-CAM E_box {fmt(loc['baseline']['grad_cam']['energy_in_box'][0])} → "
             f"{fmt(loc['method']['grad_cam']['energy_in_box'][0])}.")
    L.append("\nРисунки: `figures/training_curves.png`, `figures/per_class_f1.png`, `figures/per_class_ap.png`, "
             "`figures/significance_examples_baseline.png`, `figures/significance_examples_method.png`. Повні дані: `results.json`.\n")
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    (out / "log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nГотово за {(time.time() - t_start) / 60:.1f} хв. Звіт: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
