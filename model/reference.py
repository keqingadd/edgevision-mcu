"""core/model.c 的 numpy 参考实现，用于逐位对齐测试。

    from model.reference import forward
    grid, logits = forward(q, img96_int8)

q["rq_<layer>"] 可以是长度 2 的 (mult, shift)，也可以是 [Cout,2] 的逐通道表
（当前导出脚本一律用 per-channel）。
"""
from __future__ import annotations

import numpy as np


def requant(acc: np.ndarray, q) -> np.ndarray:
    q = np.asarray(q)
    if q.ndim == 1:
        mult, shift = int(q[0]), int(q[1])
    else:                                  # per-channel：[Cout,2]，对最后一维广播
        mult, shift = q[:, 0].astype(np.int64), q[:, 1].astype(np.int64)
    v = (acc.astype(np.int64) * mult + (np.int64(1) << (shift - 1))) >> shift

    return np.clip(v, -128, 127)


def conv3x3s2(x: np.ndarray, w: np.ndarray, q, pad_value: int, depthwise: bool = False) -> np.ndarray:
    """x:[H,W,Cin] w:[Cout,9,Cin] -> [H/2,W/2,Cout]；w 的 9 个位置按行优先。"""
    h, wd, cin = x.shape
    cout = w.shape[0]
    pad = np.full((h + 2, wd + 2, cin), pad_value, dtype=np.int8)
    pad[1:-1, 1:-1] = x
    acc = np.zeros((h // 2, wd // 2, cout), dtype=np.int32)
    for ky in range(3):
        for kx in range(3):
            patch = pad[ky:ky + h:2, kx:kx + wd:2]
            if depthwise:                                     # 每个通道独立 3x3
                wk = w[:, ky * 3 + kx, 0].astype(np.int32)     # [Cout]
                acc += patch.astype(np.int32) * wk[None, None, :]
            else:
                p2 = patch.reshape(-1, cin)
                wk = w[:, ky * 3 + kx, :].astype(np.int32)    # [Cout, Cin]
                acc += (p2.astype(np.int32) @ wk.T).reshape(h // 2, wd // 2, cout)
    return requant(acc, q)


def pointwise(x: np.ndarray, w: np.ndarray, q) -> np.ndarray:
    cout, cin = w.shape
    acc = x.reshape(-1, cin).astype(np.int32) @ w.T.astype(np.int32)
    return requant(acc, q).reshape(x.shape[0], x.shape[1], cout)


def forward(q: dict, img: np.ndarray):
    x = np.asarray(img, dtype=np.int8)
    if x.ndim == 2:
        x = x[:, :, None]
    a1 = np.maximum(conv3x3s2(x, q["c1"], q["rq_c1"], 0), 0)   # 零填充补 0，不是 -128
    a2 = np.maximum(conv3x3s2(a1, q["d2"], q["rq_d2"], 0, depthwise=True), 0)
    a3 = np.maximum(pointwise(a2, q["p2"], q["rq_p2"]), 0)
    a4 = np.maximum(conv3x3s2(a3, q["d3"], q["rq_d3"], 0, depthwise=True), 0)
    a5 = np.maximum(pointwise(a4, q["p3"], q["rq_p3"]), 0)
    pooled = a5.max(axis=(0, 1)).astype(np.int32)
    logits = pooled @ q["FC"].T.astype(np.int32) + q["BFC"]
    grid = np.array([a5[3 * by:3 * by + 3, 3 * bx:3 * bx + 3].max()
                     for by in range(4) for bx in range(4)], dtype=np.int8)
    return grid, logits


def score(diff: int, off: int) -> int:
    """与 core/model.c 的 model_score 一致：单调映射，只裁下界。"""
    return int(min(999999, max(0, int(diff) - int(off))))
