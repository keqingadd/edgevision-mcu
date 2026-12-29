"""重算浮点 vs int8 的逐类 AUROC（同一评估集、同一数据划分）。

用法（仓库根目录）:
    python tools/eval_float_vs_quant.py
输出 reports/float_vs_quant.json，README 第 1 节表格即以此为准。
int8 分数用与固件 model_score 一致的 reference.score（裁下界），不要用裸 logit 差。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from model.nets import TinyNet  # noqa: E402
from model.reference import forward as ref_forward, score  # noqa: E402
from model.train_tiny_cnn import GoodDefect, collect  # noqa: E402

DATA = Path("D:/求职资料/default-workspace/mvtec-defect-detection/data/mvtec")
CATS = ["bottle", "hazelnut", "screw", "carpet", "metal_nut", "transistor"]


def main() -> None:
    torch.set_num_threads(8)
    out = {}
    for cat in CATS:
        _, ev, _ = collect(DATA, [cat])
        q = dict(np.load(REPO / f"model/artifacts/quant_{cat}.npz"))
        off = int(q["meta"][0])
        m = TinyNet()
        m.load_state_dict(torch.load(REPO / f"model/artifacts/cls_{cat}.pt"))
        m.eval()
        ds = GoodDefect(ev)
        f_scores, q_scores, ys = [], [], []
        with torch.no_grad():
            for i, (_, y) in enumerate(ev):
                x, _ = ds[i]
                logits = m(x[None])[0]
                f_scores.append(float(logits[1] - logits[0]))
                img8 = np.clip(np.round(x[0].numpy() * 127.0), -128, 127).astype(np.int8)
                _, ql = ref_forward(q, img8)
                q_scores.append(score(int(ql[1] - ql[0]), off))
                ys.append(y)
        fa = round(float(roc_auc_score(ys, f_scores)), 4)
        qa = round(float(roc_auc_score(ys, q_scores)), 4)
        out[cat] = {"float_auroc": fa, "int8_auroc": qa, "n_eval": len(ys), "n_defect": int(sum(ys))}
        print(cat, fa, qa, len(ys), flush=True)
    (REPO / "reports/float_vs_quant.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("MEAN", round(float(np.mean([v["float_auroc"] for v in out.values()])), 4),
          round(float(np.mean([v["int8_auroc"] for v in out.values()])), 4))


if __name__ == "__main__":
    main()