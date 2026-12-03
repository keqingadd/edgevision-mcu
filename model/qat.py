"""量化感知训练（QAT）：训练时就把 int8 的取整误差喂回网络。

做法：
- 权重：每通道对称 int8 round-trip（与 export_int8 的 sym_int8_per_channel 完全一致）；
- 激活：每层 per-tensor，scale 用标定集 99.9 分位（与 export 的 --pct 99.9 一致），
  每个 epoch 重新标定一次，因为权重变了激活分布也会变；
- 梯度用直通估计（STE）：round 的梯度按 1 传，否则学不动；
- fc 的 bias 按导出时的口径折算：b_int = round(b / (a5_scale * sw_fc))，再乘回去，
  训练时就吃到 bias 量化误差。

导出时 export_int8 重新标定一遍（同 64 张、同分位），所以训练里的 scale 只是"引导"，
最终数字以 export 的报告为准。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.nets import TinyNet

ACT_KEYS = ("a1", "a2", "a3", "a4", "a5")


def fake_quant_per_channel(w: torch.Tensor) -> torch.Tensor:
    """[Cout, ...] 每通道对称 int8 round-trip，STE。"""
    s = w.abs().amax(dim=tuple(range(1, w.ndim)), keepdim=True).clamp(min=1e-8) / 127.0
    wq = (w / s).clamp(-127, 127).round() * s
    return w + (wq - w).detach()


def fake_quant_act(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """per-tensor round-trip，STE。"""
    xq = (x / scale).clamp(-127, 127).round() * scale
    return x + (xq - x).detach()


class TinyNetQAT(TinyNet):
    """与 TinyNet 同参数名（可直接 load_state_dict），forward 里加 fake-quant。"""

    def __init__(self, pct: float = 99.9) -> None:
        super().__init__()
        self.pct = pct
        self.register_buffer("qscale_in", torch.tensor(1.0 / 127.0))   # 输入与导出的 a0 一致
        for k in ACT_KEYS:
            self.register_buffer(f"qscale_{k}", torch.tensor(1.0))

    # ---- fake-quant 包装 ----
    def _conv(self, mod: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, fake_quant_per_channel(mod.weight), None,
                        mod.stride, mod.padding, mod.dilation, mod.groups)

    def _linear(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_per_channel(self.fc.weight)
        sw = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0      # [2]
        # bias 导出成 int32：round(b / (a5 * sw))，训练时吃同样的误差
        b = (self.fc.bias / (self.qscale_a5 * sw)).round() * (self.qscale_a5 * sw)
        return F.linear(x, w, b)

    # ---- 标定 ----
    @torch.no_grad()
    def calibrate(self, xs: torch.Tensor) -> None:
        """xs: [N,1,96,96]；按当前权重算各层 99.9 分位写回 qscale_*。"""
        self.eval()
        # 与 export_int8.calibrate 完全同口径：**纯浮点前向**取分位。
        # 早先在这条链上插 fake-quant，taps 会被上一层的陈旧 scale 污染——
        # 刻度差 127 倍时反复标定会自激（AUROC 0.83→0.63），且与导出的 scale 对不上。
        x = xs
        taps = []
        for mod in (self.c1, self.d2, self.p2, self.d3, self.p3):
            x = torch.relu(mod(x))
            taps.append(x)
        for key, t in zip(ACT_KEYS, taps):
            # scale 语义 = 每个 int8 台阶的真实步长 = p99.9 / 127（与 export_int8 的
            # scale_a* 一致；写成裸分位会让激活只剩 0/±step 三个电平，AUROC 崩到 0.6~0.8）
            s = torch.quantile(t.flatten().float(), self.pct / 100.0) / 127.0
            getattr(self, f"qscale_{key}").copy_(s.clamp(min=1e-6))

    # ---- forward ----
    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = fake_quant_act(x, self.qscale_in)
        for mod, key in zip((self.c1, self.d2, self.p2, self.d3, self.p3), ACT_KEYS):
            x = torch.relu(self._conv(mod, x))
            x = fake_quant_act(x, getattr(self, f"qscale_{key}"))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._linear(self.features(x).amax(dim=(2, 3)))

    def forward_float(self, x: torch.Tensor) -> torch.Tensor:
        """纯浮点前向（同一份权重、不插 fake-quant）——蒸馏的老师。"""
        for mod in (self.c1, self.d2, self.p2, self.d3, self.p3):
            x = torch.relu(mod(x))
        return F.linear(x.amax(dim=(2, 3)), self.fc.weight, self.fc.bias)

    def export_state_dict(self) -> dict:
        """去掉 qscale_* 缓冲，只留 TinyNet 能加载的权重。"""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("qscale_")}
