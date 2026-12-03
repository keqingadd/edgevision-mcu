"""每个类别训练一个小模型（预加载到内存，几十秒一个类别）。

端侧 Flash 放得下 N 个 38KB 模型，换产线就是换一个权重表。
    python -m model.train_per_class --cats bottle,carpet,metal_nut
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score

from model.nets import TinyNet
from model.train_tiny_cnn import CROP, IMG, collect

torch.set_num_threads(8)


def load_array(items, train: bool, rng: random.Random):
    xs = np.zeros((len(items), 1, IMG, IMG), np.float32)
    ys = np.zeros(len(items), np.int64)
    for i, (path, label) in enumerate(items):
        img = Image.open(path).convert("L")
        w, h = img.size
        s = int(min(w, h) * CROP)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
        img = img.resize((IMG, IMG), Image.BILINEAR)
        a = np.asarray(img, np.float32)
        if train and rng.random() < 0.5:
            a = a[:, ::-1].copy()
        xs[i, 0] = a / 127.5 - 1.0
        ys[i] = label
    return torch.from_numpy(xs), torch.from_numpy(ys)


def train_one(cat: str, data: Path, epochs: int, seed: int = 0):
    train_items, eval_items, _ = collect(data, [cat])
    rng = random.Random(seed)
    X, Y = load_array(train_items, True, rng)
    Xf, Yf = load_array(train_items, False, random.Random(seed))
    X = torch.cat([X, Xf]); Y = torch.cat([Y, Yf])
    Xe, Ye = load_array(eval_items, False, random.Random(seed))

    torch.manual_seed(seed)
    model = TinyNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_pos = int(Y.sum()); n_neg = len(Y) - n_pos
    lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, n_neg / max(1, n_pos)], dtype=torch.float32))
    n = len(X); bs = 32
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            lossf(model(X[idx]), Y[idx]).backward()
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(Xe), 1)[:, 1].numpy()
    return model, float(roc_auc_score(Ye.numpy(), p)), len(eval_items)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/求职资料/default-workspace/mvtec-defect-detection/data/mvtec")
    ap.add_argument("--cats", default="bottle,hazelnut,screw,carpet,metal_nut,transistor")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--outdir", default="model/artifacts")
    ap.add_argument("--report", default="reports/per_class.json")
    args = ap.parse_args()

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    res = {}
    for cat in [c.strip() for c in args.cats.split(",") if c.strip()]:
        model, auc, n_eval = train_one(cat, Path(args.data), args.epochs)
        torch.save(model.state_dict(), out / f"cls_{cat}.pt")
        res[cat] = {"image_auroc": round(auc, 4), "eval_items": n_eval}
        print(f"{cat:12s} image_auroc {auc:.4f}  (eval {n_eval})", flush=True)
    mean = float(np.mean([v["image_auroc"] for v in res.values()]))
    print(f"mean {mean:.4f}", flush=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps({"per_class": res, "mean": round(mean, 4),
                                             "epochs": args.epochs}, ensure_ascii=False, indent=2),
                                 encoding="utf-8")


if __name__ == "__main__":
    main()
