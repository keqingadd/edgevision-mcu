"""把训练好的 TinyNet 量化成 int8 并生成 core/model_data.h。

量化口径：**权重 per-channel 对称量化**（每个输出通道一个 scale），激活 per-tensor；
每层每个输出通道折成一对自己 (mult, shift)；fc 的 bias 折进 int32（按该通道权重 scale）。
报告里的 AUROC 是用**量化后的整数推理**（model/reference.py）在评估集上算的。

per-channel 的动机：bottle 的缺陷 logit 差能到 70 万、良品只有几千，per-tensor 一个
scale 要同时覆盖两者，小差异全被量化台阶吃掉（AUROC 0.892→0.737）。给每个输出通道
单独定标后，通道内的动态范围小得多。

    python -m model.export_int8 --ckpt model/artifacts/cls_bottle.pt --cats bottle \
        --header core/model_bottle_data.h --npz model/artifacts/quant_bottle.npz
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


def sym_int8_per_channel(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """w:[Cout, ...] -> (int8 权重, 每通道 scale[Cout])"""
    flat = w.reshape(w.shape[0], -1)
    scales = np.abs(flat).max(axis=1) / 127.0
    scales = np.maximum(scales, 1e-8).astype(np.float64)
    q = np.clip(np.round(w / scales.reshape((-1,) + (1,) * (w.ndim - 1))), -127, 127).astype(np.int8)
    return q, scales


def choose_requant(f: float) -> tuple[int, int]:
    if f <= 0:
        return 1, 30
    shift = max(1, min(30, int(np.floor(np.log2((1 << 30) / f)))))
    mult = max(1, min((1 << 30) - 1, int(round(f * (1 << shift)))))
    return mult, shift


def calibrate(model: TinyNet, xs: torch.Tensor, pct: float = 99.9) -> dict[str, float]:
    """按**所有标定图所有像素**的 pct 分位定激活 scale。

    用 max 定标会被单个极端像素拉高整层的刻度，绝大多数像素都挤在 ±3 个量化台阶里；
    bottle 上 max → p99.9 让 int8 AUROC 从 0.846 涨到 0.90（见 reports/quant_report.json）。
    """
    out, x = {}, xs
    with torch.no_grad():
        for key, layer in [("a1", "c1"), ("a2", "d2"), ("a3", "p2"), ("a4", "d3"), ("a5", "p3")]:
            x = torch.relu(getattr(model, layer)(x))
            out[key] = float(torch.quantile(x.flatten().float(), pct / 100.0).item())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model/artifacts/tiny_cnn.pt")
    ap.add_argument("--data", default="D:/求职资料/default-workspace/mvtec-defect-detection/data/mvtec")
    ap.add_argument("--cats", default="bottle,hazelnut,screw,carpet,metal_nut,transistor")
    ap.add_argument("--calib", type=int, default=64)
    ap.add_argument("--pct", type=float, default=99.9, help="激活 scale 用的分位数（100=max）")
    ap.add_argument("--header", default="core/model_data.h")
    ap.add_argument("--npz", default="model/artifacts/quant.npz")
    ap.add_argument("--report", default="reports/quant_report.json")
    args = ap.parse_args()

    cats = [c.strip() for c in args.cats.split(",") if c.strip()]
    train_items, eval_items, _ = collect(Path(args.data), cats)
    model = TinyNet()
    sd = torch.load(args.ckpt)
    # QAT ckpt（model/train_qat.py 产物）带 qscale_* 缓冲，导出只认网络权重
    sd = {k: v for k, v in sd.items() if not k.startswith("qscale_")}
    model.load_state_dict(sd)
    model.eval()

    ds_tr, ds_ev = GoodDefect(train_items), GoodDefect(eval_items)
    idx = np.linspace(0, len(train_items) - 1, min(args.calib, len(train_items))).astype(int)
    Xc = torch.stack([ds_tr[int(i)][0] for i in idx])
    acts = calibrate(model, Xc, args.pct)
    a_scale = {"a0": 1.0 / 127.0}
    for k, v in acts.items():
        a_scale[k] = max(v, 1e-6) / 127.0

    layers = [("c1", "a0", "a1"), ("d2", "a1", "a2"), ("p2", "a2", "a3"),
              ("d3", "a3", "a4"), ("p3", "a4", "a5")]
    qw, rq, sws = {}, {}, {}
    for name, ain, aout in layers:
        w = getattr(model, name).weight.detach().numpy().astype(np.float64)
        cout, cin = w.shape[0], w.shape[1]
        w = (w.reshape(cout, cin, 9).transpose(0, 2, 1) if w.ndim == 4 and w.shape[2] == 3
             else w.reshape(cout, cin))
        q, sw = sym_int8_per_channel(w)
        qw[name], sws[name] = q, sw
        f = sw * a_scale[ain] / a_scale[aout]          # 每个输出通道一个 requant
        rq[name] = np.array([choose_requant(float(v)) for v in f], dtype=np.int32)
    fc_w = model.fc.weight.detach().numpy().astype(np.float64)
    qfc, sw_fc = sym_int8_per_channel(fc_w)
    bias_q = np.round(model.fc.bias.detach().numpy() / (sw_fc * a_scale["a5"])).astype(np.int32)

    q = {**qw, "FC": qfc, "BFC": bias_q, **{f"rq_{k}": v for k, v in rq.items()},
         **{f"wscale_{k}": v for k, v in sws.items()}, "wscale_FC": sw_fc}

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

    def rq_arr(name, table):
        rows = ",".join(f"{{{int(m)},{int(s)}}}" for m, s in table)
        return f"static const ev_requant {name}[{len(table)}] = {{{rows}}};"

    weight_bytes = int(sum(v.size for v in qw.values()) + qfc.size)
    requant_bytes = int(8 * sum(len(v) for v in rq.values()))
    lines = ["/* 由 model/export_int8.py 生成，勿手改（权重 per-channel int8） */",
             "#ifndef EV_MODEL_DATA_H", "#define EV_MODEL_DATA_H", '#include "quant.h"',
             f'#define EV_ACT0_SCALE {a_scale["a0"]!r}f']
    for k in ["a1", "a2", "a3", "a4", "a5"]:
        lines.append(f'#define EV_{k.upper()}_SCALE {a_scale[k]!r}f')
    for name, _, _ in layers:
        lines.append(rq_arr(f"RQ_{name.upper()}", rq[name]))
    lines += [f'#define EV_SCORE_OFF {int(round(off))}', f'#define EV_THRESHOLD {thr}',
              arr("W_C1", qw["c1"]), arr("W_D2", qw["d2"]), arr("W_P2", qw["p2"]),
              arr("W_D3", qw["d3"]), arr("W_P3", qw["p3"]), arr("W_FC", qfc),
              f"static const int32_t B_FC[2] = {{{int(bias_q[0])},{int(bias_q[1])}}};", "#endif"]
    Path(args.header).write_text(chr(10).join(lines) + chr(10), encoding="utf-8")

    all_sw = np.concatenate([v for v in sws.values()] + [sw_fc])
    report = {"cats": cats, "ckpt": args.ckpt, "quantized_image_auroc": round(auc, 4),
              "scheme": f"per-channel 权重量化 + per-tensor 激活（{args.pct} 分位标定）",
              "act_pct": args.pct,
              "threshold": thr, "score_off": int(round(off)),
              "params": weight_bytes, "weight_bytes": weight_bytes,
              "requant_bytes": requant_bytes,
              "w_scale_ratio_max_top1": round(float(all_sw.max() / np.median(all_sw)), 2),
              "eval_items": len(eval_items),
              "act_scales": {k: round(v, 6) for k, v in a_scale.items()},
              "threshold_source": "训练集良品分数 99.5 分位"}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
