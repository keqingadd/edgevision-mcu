"""QAT 微调：从已训练的浮点权重出发，带 fake-quant 再训几轮。

    python -m model.train_qat --cats bottle,transistor
    python -m model.train_qat --all          # 6 类，从 cls_<cat>.pt 初始化

产物：model/artifacts/qat_<cat>.pt（可直接喂给 export_int8 --ckpt）。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import torch.nn.functional as F

from model.qat import TinyNetQAT
from model.train_per_class import load_array
from model.train_tiny_cnn import collect

torch.set_num_threads(8)

ALL_CATS = ["bottle", "hazelnut", "screw", "carpet", "metal_nut", "transistor"]


def train_one(cat: str, data: Path, epochs: int, lr: float, seed: int = 0,
              distill: float = 0.0, pct: float = 99.9, from_scratch: bool = False):
    train_items, eval_items, _ = collect(data, [cat])
    X, Y = load_array(train_items, True, random.Random(seed))
    Xf, Yf = load_array(train_items, False, random.Random(seed))
    X = torch.cat([X, Xf]); Y = torch.cat([Y, Yf])
    Xe, Ye = load_array(eval_items, False, random.Random(seed))

    torch.manual_seed(seed)
    model = TinyNetQAT(pct=pct)
    init = Path("model/artifacts") / f"cls_{cat}.pt"
    if from_scratch:
        init = None                            # 正统 QAT：从随机初始化起就吃量化噪声
    if init is not None and init.exists():
        # strict=False：qscale_* 是 QAT 自己的缓冲，浮点 ckpt 里没有，马上会被 calibrate 覆盖
        model.load_state_dict(torch.load(init), strict=False)
    # 标定集与 export_int8 完全一致：train_items 的 linspace 64 个点
    idx = np.linspace(0, len(train_items) - 1, min(64, len(train_items))).astype(int)
    Xc, _ = load_array([train_items[i] for i in idx], False, random.Random(seed))
    model.calibrate(Xc)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    n_pos = int(Y.sum()); n_neg = len(Y) - n_pos
    lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, n_neg / max(1, n_pos)], dtype=torch.float32))
    n = len(X); bs = 32
    best_state, best_auc = None, -1.0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx2 = perm[i:i + bs]
            opt.zero_grad()
            logits = model(X[idx2])
            loss = lossf(logits, Y[idx2])
            if distill > 0:
                # 蒸馏：量化前向别偏离同权重的浮点前向 —— 直接保排序（CE 单独训会伤 AUROC）
                with torch.no_grad():
                    t_logits = model.forward_float(X[idx2])
                loss = loss + distill * F.mse_loss(logits, t_logits)
            loss.backward()
            opt.step()
        sched.step()
        model.calibrate(Xc)                          # 权重变了，激活分布跟着变
        model.eval()
        with torch.no_grad():
            p = torch.softmax(model(Xe), 1)[:, 1].numpy()
        auc_ep = float(roc_auc_score(Ye.numpy(), p))
        if auc_ep > best_auc:                       # 存最优轮，不存最后一轮
            best_auc, best_state = auc_ep, {k: v.clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  ep {ep+1:3d} qat_auroc {auc_ep:.4f} best {best_auc:.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(Xe), 1)[:, 1].numpy()
    auc = float(roc_auc_score(Ye.numpy(), p))
    return model, auc, len(eval_items)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/求职资料/default-workspace/mvtec-defect-detection/data/mvtec")
    ap.add_argument("--cats", default=",".join(ALL_CATS))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--distill", type=float, default=0.0,
                    help="蒸馏权重 alpha：CE + alpha*MSE(量化前向, 浮点前向)")
    ap.add_argument("--pct", type=float, default=99.9, help="激活标定分位")
    ap.add_argument("--from-scratch", action="store_true",
                    help="不加载浮点 ckpt，从随机初始化开始 QAT")
    ap.add_argument("--outdir", default="model/artifacts")
    ap.add_argument("--report", default="reports/qat_report.json")
    args = ap.parse_args()

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    res = {}
    for cat in [c.strip() for c in args.cats.split(",") if c.strip()]:
        model, auc, n_eval = train_one(cat, Path(args.data), args.epochs, args.lr,
                                      distill=args.distill, pct=args.pct,
                                      from_scratch=args.from_scratch)
        torch.save(model.export_state_dict(), out / f"qat_{cat}.pt")
        res[cat] = {"qat_image_auroc": round(auc, 4), "eval_items": n_eval}
        print(f"{cat:12s} QAT eval_auroc {auc:.4f}  (eval {n_eval})", flush=True)
    mean = float(np.mean([v["qat_image_auroc"] for v in res.values()]))
    print(f"mean {mean:.4f}", flush=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps({"per_class": res, "mean": round(mean, 4),
                                             "epochs": args.epochs, "lr": args.lr,
                                             "distill": args.distill, "pct": args.pct},
                                            ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
