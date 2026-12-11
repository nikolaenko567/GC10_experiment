# -*- coding: utf-8 -*-
"""
Завантаження та підготовка GC10-DET (дзеркало imaadd05/gc10-det на Hugging Face, формат COCO).

Зображення один раз зменшуються до робочого розміру і кешуються (uint8), щоб навчання
не впиралось у декодування JPEG 2048x1000.
"""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

HF_REPO = "imaadd05/gc10-det"

# Оригінальна нумерація класів GC10-DET (Lv et al., Sensors 2020)
GC10_ID_TO_NAME = {
    1: "punching_hole", 2: "welding_line", 3: "crescent_gap", 4: "water_spot", 5: "oil_spot",
    6: "silk_spot", 7: "inclusion", 8: "rolled_pit", 9: "crease", 10: "waist_folding",
}
CLASS_NAMES_UA = {
    "punching_hole": "пробивний отвір", "welding_line": "зварний шов", "crescent_gap": "серпоподібний розрив",
    "water_spot": "водяна пляма", "oil_spot": "масляна пляма", "silk_spot": "шовковиста пляма",
    "inclusion": "включення", "rolled_pit": "прокатна раковина", "crease": "складка",
    "waist_folding": "поперечна складка",
}


def ensure_dataset(root) -> Path:
    """Завантажує датасет з Hugging Face, якщо його ще немає у root."""
    root = Path(root)
    if (root / "train" / "_annotations.coco.json").exists():
        return root
    from huggingface_hub import snapshot_download
    print(f"Завантаження {HF_REPO} у {root} (близько 314 МБ)...")
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", local_dir=str(root))
    return root


# Транслітеровані назви класів у дзеркалі Roboflow/Hugging Face
PINYIN_TO_NAME = {
    "chongkong": "punching_hole", "hanfeng": "welding_line", "yueyawan": "crescent_gap", "shuiban": "water_spot",
    "youban": "oil_spot", "siban": "silk_spot", "yiwu": "inclusion", "yahen": "rolled_pit", "zhehen": "crease",
    "yaozhed": "waist_folding", "yaozhe": "waist_folding",
}


def _norm_cat_name(name: str) -> str:
    s = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    if s.isdigit() and int(s) in GC10_ID_TO_NAME:
        return GC10_ID_TO_NAME[int(s)]
    for key, val in PINYIN_TO_NAME.items():  # варіанти на кшталт "1_chongkong"
        if key in s:
            return val
    for key in GC10_ID_TO_NAME.values():  # варіанти на кшталт "1_punching_hole"
        if key in s:
            return key
    return s


def parse_coco(json_path, classes=None):
    """Повертає (classes, records). records: list of dict(file, width, height, boxes=[(ci, x, y, w, h)])."""
    json_path = Path(json_path)
    d = json.loads(json_path.read_text(encoding="utf-8"))
    n_ann = Counter(a["category_id"] for a in d["annotations"])
    cat_name = {c["id"]: _norm_cat_name(c["name"]) for c in d["categories"]}
    if classes is None:
        # Roboflow додає кореневу категорію без анотацій: відкидаємо все, що не має жодної рамки
        used = [c for c in sorted(d["categories"], key=lambda c: c["id"]) if n_ann.get(c["id"], 0) > 0]
        classes = []
        for c in used:
            nm = cat_name[c["id"]]
            if nm not in classes:
                classes.append(nm)
    cls_index = {nm: i for i, nm in enumerate(classes)}
    img_dir = json_path.parent
    images = {im["id"]: im for im in d["images"]}
    boxes = {im_id: [] for im_id in images}
    skipped = 0
    for a in d["annotations"]:
        nm = cat_name.get(a["category_id"])
        if nm not in cls_index:
            skipped += 1
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        boxes[a["image_id"]].append((cls_index[nm], float(x), float(y), float(w), float(h)))
    if skipped:
        print(f"  попередження: {skipped} анотацій з невідомими класами пропущено ({json_path.name})")
    records = []
    for im_id, im in sorted(images.items(), key=lambda kv: kv[1]["file_name"]):
        records.append(dict(file=str(img_dir / im["file_name"]), width=im["width"], height=im["height"],
                            boxes=boxes[im_id]))
    return classes, records


def build_cache(records, size, cache_file=None):
    """Зменшує всі зображення до size=(W, H) у відтінках сірого; повертає uint8-масив N x H x W."""
    W, H = size
    if cache_file is not None and Path(cache_file).exists():
        arr = np.load(cache_file)
        if arr.shape == (len(records), H, W):
            return arr
    arr = np.zeros((len(records), H, W), dtype=np.uint8)
    for i, r in enumerate(records):
        im = Image.open(r["file"])
        im.draft("L", (W * 2, H * 2))  # швидке DCT-масштабування під час декодування JPEG
        im = im.convert("L").resize((W, H), Image.BILINEAR)
        arr[i] = np.asarray(im)
        if (i + 1) % 500 == 0:
            print(f"  підготовлено {i + 1}/{len(records)} зображень")
    if cache_file is not None:
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, arr)
    return arr


def labels_matrix(records, n_classes):
    y = np.zeros((len(records), n_classes), dtype=np.float32)
    for i, r in enumerate(records):
        for b in r["boxes"]:
            y[i, b[0]] = 1.0
    return y


def split_train_val(records, n_classes, val_frac=0.15, seed=0):
    """Стратифікований поділ для багатозначних міток: ключ стратифікації - найрідкісніший клас зображення."""
    y = labels_matrix(records, n_classes)
    counts = y.sum(0)
    keys = []
    for i in range(len(records)):
        pos = np.where(y[i] > 0)[0]
        keys.append(int(pos[np.argmin(counts[pos])]) if len(pos) else -1)
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    for k in sorted(set(keys)):
        idx = [i for i, kk in enumerate(keys) if kk == k]
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))
        if len(idx) >= 3:
            n_val = max(1, n_val)
        val_idx += idx[:n_val]
        train_idx += idx[n_val:]
    return sorted(train_idx), sorted(val_idx)


def boxes_to_grid_mask(boxes, img_w, img_h, scale_x, scale_y, grid, n_classes):
    """Маска значущих комірок C x gh x gw: комірка = 1, якщо її перекриває рамка класу c."""
    gh, gw = grid
    mask = torch.zeros(n_classes, gh, gw)
    cell_w = img_w / gw
    cell_h = img_h / gh
    for (c, x, y, w, h) in boxes:
        x0, y0 = x * scale_x, y * scale_y
        x1, y1 = (x + w) * scale_x, (y + h) * scale_y
        c0 = max(0, min(gw - 1, int(math.floor(x0 / cell_w))))
        c1 = min(gw, int(math.ceil(x1 / cell_w)))
        r0 = max(0, min(gh - 1, int(math.floor(y0 / cell_h))))
        r1 = min(gh, int(math.ceil(y1 / cell_h)))
        if c1 <= c0:
            c1 = c0 + 1
        if r1 <= r0:
            r1 = r0 + 1
        mask[c, r0:r1, c0:c1] = 1.0
    return mask


class GC10Dataset(Dataset):
    MEAN, STD = 0.449, 0.226  # усереднені ImageNet-статистики для сірого каналу

    def __init__(self, imgs, records, n_classes, grid, augment=False):
        self.imgs = imgs
        self.records = records
        self.n_classes = n_classes
        self.grid = grid
        self.augment = augment
        self.H, self.W = imgs.shape[1], imgs.shape[2]

    def __len__(self):
        return len(self.records)

    def scaled_boxes(self, i):
        r = self.records[i]
        sx, sy = self.W / r["width"], self.H / r["height"]
        return [(c, x * sx, y * sy, w * sx, h * sy) for (c, x, y, w, h) in r["boxes"]]

    def __getitem__(self, i):
        r = self.records[i]
        img = torch.from_numpy(self.imgs[i]).float() / 255.0  # H x W
        sx, sy = self.W / r["width"], self.H / r["height"]
        mask = boxes_to_grid_mask(r["boxes"], self.W, self.H, sx, sy, self.grid, self.n_classes)
        labels = torch.zeros(self.n_classes)
        for b in r["boxes"]:
            labels[b[0]] = 1.0
        if self.augment:
            if torch.rand(1).item() < 0.5:
                img = img.flip(1)
                mask = mask.flip(2)
            if torch.rand(1).item() < 0.5:
                img = img.flip(0)
                mask = mask.flip(1)
            a = 1.0 + (torch.rand(1).item() - 0.5) * 0.4
            b = (torch.rand(1).item() - 0.5) * 0.2
            img = (img * a + b).clamp(0, 1)
        img = (img - self.MEAN) / self.STD
        img = img.unsqueeze(0).repeat(3, 1, 1)
        return img, labels, mask, i
