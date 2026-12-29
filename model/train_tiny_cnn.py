"""训练端侧小 CNN（96x96 灰度，好品/缺陷 二分类）。

输入取每张图的中心 50% 区域再缩放：与固件的"只缓存中心 ROI"一致。
    python -m model.train_tiny_cnn --cats bottle,hazelnut,screw,carpet,metal_nut,transistor
"""
from __future__ import annotations

import argparse
import json
import random
import zlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from model.nets import TinyNet

IMG = 96
CROP = 0.5


def load_gray(path: Path, rng: random.Random | None = None, train: bool = False) -> np.ndarray:
    img = Image.open(path).convert("L")
    w, h = img.size
    s = int(min(w, h) * CROP)
    if train and rng is not None:
        s = int(min(w, h) * rng.uniform(0.46, 0.54))
        dx, dy = rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)
        x0 = max(0, min(w - s, int(w * (0.5 + dx)) - s // 2))
        y0 = max(0, min(h - s, int(h * (0.5 + dy)) - s // 2))
    else:
        x0, y0 = (w - s) // 2, (h - s) // 2
    img = img.crop((x0, y0, x0 + s, y0 + s)).resize((IMG, IMG), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8).astype(np.float32)
    if train and rng is not None and rng.random() < 0.5:
        arr = arr[:, ::-1].copy()
    return arr


class GoodDefect(Dataset):
    def __init__(self, items: list[tuple[Path, int]], train: bool = False, seed: int = 0) -> None:
        self.items = items
        self.train = train
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, label = self.items[i]
        x = load_gray(path, self.rng, self.train) / 127.5 - 1.0
        return torch.from_numpy(x.astype(np.float32))[None], label


def collect(data: Path, cats: list[str], neg_frac: float = 0.6):
    train_items, eval_items, meta = [], [], {}
    for cat in cats:
        root = data / cat
        goods = sorted((root / "train" / "good").glob("*.png"))
        test_good = sorted((root / "test" / "good").glob("*.png"))
        defects = sorted(p for d in (root / "test").iterdir()
                         if d.is_dir() and d.name != "good" for p in d.glob("*.png"))
        # 用 crc32 而不是 hash()：str 的 hash 每次进程启动都变，会让训练/评估的
        # 缺陷划分跟着变，报告里的数字无法复现（曾导致同一模型两次导出 AUROC 差 0.1）。
        rng = random.Random(zlib.crc32(cat.encode("utf-8")))
        rng.shuffle(defects)
        cut = int(len(defects) * neg_frac)
        train_items += [(p, 0) for p in goods] + [(p, 1) for p in defects[:cut]]
        eval_items += [(p, 0) for p in test_good] + [(p, 1) for p in defects[cut:]]
        meta[cat] = {"train_good": len(goods), "defect_train": cut,
                     "eval_good": len(test_good), "defect_eval": len(defects) - cut}
    return train_items, eval_items, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/求职资料/default-workspace/mvtec-defect-detection/data/mvtec")
    ap.add_argument("--cats", default="bottle,hazelnut,screw,carpet,metal_nut,transistor")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="model/artifacts/tiny_cnn.pt")
    ap.add_argument("--report", default="reports/tiny_cnn_report.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    cats = [c.strip() for c in args.cats.split(",") if c.strip()]
    train_items, eval_items, meta = collect(Path(args.data), cats)
    print(f"train={len(train_items)} eval={len(eval_items)} cats={cats}", flush=True)

    dl = DataLoader(GoodDefect(train_items, train=True, seed=args.seed),
                    batch_size=args.batch, shuffle=True, num_workers=0)
    model = TinyNet()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    n_pos = sum(1 for _, y in train_items if y == 1)
    n_neg = len(train_items) - n_pos
    lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, n_neg / max(1, n_pos)], dtype=torch.float32))

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss) * len(yb)
        if ep % 5 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                xs = torch.stack([GoodDefect(eval_items)[i][0] for i in range(len(eval_items))])
                ys = np.array([y for _, y in eval_items])
                p = torch.softmax(model(xs), 1)[:, 1].numpy()
            print(f"ep {ep:3d} loss {total/len(train_items):.4f} "
                  f"eval_auroc {roc_auc_score(ys, p):.3f} {time.time()-t0:.0f}s", flush=True)

    model.eval()
    with torch.no_grad():
        xs = torch.stack([GoodDefect(eval_items)[i][0] for i in range(len(eval_items))])
        p = torch.softmax(model(xs), 1)[:, 1].numpy()
    ys = np.array([y for _, y in eval_items])
    per_cat = {}
    for cat in cats:
        idx = [i for i, (path, _) in enumerate(eval_items) if path.parent.parent.parent.name == cat]
        per_cat[cat] = round(float(roc_auc_score(ys[idx], p[idx])), 4)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    report = {
        "cats": cats, "eval_items": len(eval_items),
        "image_auroc_mean": round(float(np.mean(list(per_cat.values()))), 4),
        "image_auroc_per_cat": per_cat, "meta": meta,
        "params": sum(q.numel() for q in model.parameters()),
        "crop": CROP, "input": IMG, "epochs": args.epochs,
    }
    rp = Path(args.report); rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
