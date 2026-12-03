"""把训练好的 TinyNet 量化成 int8 并生成 core/model_data.h。

量化口径：权重与激活都做 per-tensor 对称量化（0 点 = 0），每层折成 (mult, shift)；
fc 的 bias 折进 int32。报告里的 AUROC 是用**量化后的整数推理**（model/reference.py）
在评估集上算的，不是浮点模型的分数。

    python -m model.export_int8 --ckpt model/artifacts/cls_bottle.pt --cats bottle
    python -m model.export_int8 --ckpt model/artifacts/tiny_cnn.pt          # 6 类共享模型
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from model.nets import TinyNet
from model.reference import forward as ref_forward
from model.reference import score as ref_score
from model.train_tiny_cnn import GoodDefect, collect


def sym_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    scale = float(np.abs(x).max()) / 127.0 or 1e-8
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def choose_requant(f: float) -> tuple[int, int]:
    if f <= 0:
        return 1, 30
    shift = max(1, min(30, int(np.floor(np.log2((1 << 30) / f)))))
    mult = max(1, min((1 << 30) - 1, int(round(f * (1 << shift)))))
    return mult, shift


def calibrate(model: TinyNet, xs: torch.Tensor) -> dict[str, float]:
    out, x = {}, xs
    with torch.no_grad():
        for key, layer in [("a1", "c1"), ("a2", "d2"), ("a3", "p2"), ("a4", "d3"), ("a5", "p3")]:
            x = torch.relu(getattr(model, layer)(x))
            out[key] = float(x.max().item())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model/artifacts/tiny_cnn.pt")
    ap.add_argument("--data", default="D:/求职资料/default-workspace/mvtec-defect-detection/data/mvtec")
    ap.add_argument("--cats", default="bottle,hazelnut,screw,carpet,metal_nut,transistor")
    ap.add_argument("--calib", type=int, default=64)
    ap.add_argument("--header", default="core/model_data.h")
    ap.add_argument("--npz", default="model/artifacts/quant.npz")
    ap.add_argument("--report", default="reports/quant_report.json")
    args = ap.parse_args()

    cats = [c.strip() for c in args.cats.split(",") if c.strip()]
    train_items, eval_items, _ = collect(Path(args.data), cats)
    model = TinyNet()
    model.load_state_dict(torch.load(args.ckpt))
    model.eval()

    ds_tr, ds_ev = GoodDefect(train_items), GoodDefect(eval_items)
    idx = np.linspace(0, len(train_items) - 1, min(args.calib, len(train_items))).astype(int)
    Xc = torch.stack([ds_tr[int(i)][0] for i in idx])
    acts = calibrate(model, Xc)
    a_scale = {"a0": 1.0 / 127.0}
    for k, v in acts.items():
        a_scale[k] = max(v, 1e-6) / 127.0

    layers = [("c1", "a0", "a1"), ("d2", "a1", "a2"), ("p2", "a2", "a3"),
              ("d3", "a3", "a4"), ("p3", "a4", "a5")]
    qw, rq = {}, {}
    for name, ain, aout in layers:
        w = getattr(model, name).weight.detach().numpy().astype(np.float64)
        cout, cin = w.shape[0], w.shape[1]
        w = (w.reshape(cout, cin, 9).transpose(0, 2, 1) if w.ndim == 4 and w.shape[2] == 3
             else w.reshape(cout, cin))
        q, sw = sym_int8(w)
        qw[name] = q
        rq[name] = choose_requant(sw * a_scale[ain] / a_scale[aout])
    fc_w = model.fc.weight.detach().numpy().astype(np.float64)
    qfc, sw_fc = sym_int8(fc_w)
    bias_q = np.round(model.fc.bias.detach().numpy() / (sw_fc * a_scale["a5"])).astype(np.int32)

    q = {**qw, "FC": qfc, "BFC": bias_q, **{f"rq_{k}": np.array(v) for k, v in rq.items()}}

    def sample_diff(items) -> np.ndarray:
        out = []
        for i, (path, _) in enumerate(items):
            img = (ds_ev if items is eval_items else ds_tr)[i][0][0].numpy()
            img8 = np.clip(np.round(img * 127.0), -128, 127).astype(np.int8)
            _, logits = ref_forward(q, img8)
            out.append(int(logits[1] - logits[0]))
        return np.array(out)

    diff_ev = sample_diff(eval_items)
    ye = np.array([y for _, y in eval_items])
    diff_good = sample_diff([it for it in train_items if it[1] == 0])

    # 分数直接是"logit 差 - 偏移"，只做下界截断：单调变换保护排序，不过早饱和
    off = float(np.percentile(diff_good, 1.0)) if len(diff_good) else float(diff_ev.min())
    scores = np.array([ref_score(int(d), int(round(off))) for d in diff_ev], dtype=np.float64)
    auc = float(roc_auc_score(ye, scores)) if len(np.unique(ye)) > 1 else float("nan")
    thr = int(np.percentile([ref_score(int(d), int(round(off))) for d in diff_good], 99.5))

    np.savez(args.npz, **q, **{f"scale_{k}": v for k, v in a_scale.items()},
             meta=np.array([off, 0, thr], dtype=np.float64))

    def arr(name, x):
        flat = x.reshape(-1).tolist()
        return f"static const int8_t {name}[{len(flat)}] = {{{','.join(str(int(v)) for v in flat)}}};"

    lines = ["/* 由 model/export_int8.py 生成，勿手改 */",
             "#ifndef EV_MODEL_DATA_H", "#define EV_MODEL_DATA_H", '#include "quant.h"',
             f'#define EV_ACT0_SCALE {a_scale["a0"]!r}f']
    for k in ["a1", "a2", "a3", "a4", "a5"]:
        lines.append(f'#define EV_{k.upper()}_SCALE {a_scale[k]!r}f')
    for name, _, _ in layers:
        lines.append(f'#define EV_RQ_{name.upper()} {{ {rq[name][0]}, {rq[name][1]} }}')
    lines += [f'#define EV_SCORE_OFF {int(round(off))}', f'#define EV_THRESHOLD {thr}',
              arr("W_C1", qw["c1"]), arr("W_D2", qw["d2"]), arr("W_P2", qw["p2"]),
              arr("W_D3", qw["d3"]), arr("W_P3", qw["p3"]), arr("W_FC", qfc),
              f"static const int32_t B_FC[2] = {{{int(bias_q[0])},{int(bias_q[1])}}};", "#endif"]
    Path(args.header).write_text(chr(10).join(lines) + chr(10), encoding="utf-8")

    report = {"cats": cats, "ckpt": args.ckpt, "quantized_image_auroc": round(auc, 4),
              "threshold": thr, "score_off": int(round(off)),
              "params": int(sum(v.size for v in qw.values()) + qfc.size),
              "weight_bytes": int(sum(v.size for v in qw.values()) + qfc.size),
              "eval_items": len(eval_items),
              "act_scales": {k: round(v, 6) for k, v in a_scale.items()},
              "requant": {k: list(v) for k, v in rq.items()},
              "threshold_source": "训练集良品分数 99.5 分位"}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
