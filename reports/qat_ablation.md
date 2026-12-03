# QAT 消融报告：量化感知训练为什么不采用

日期：2026-12-03。所有数字均为**同一导出口径实测**（export_int8 量化整数推理、
eval 集图像级 AUROC、6 类平均），没有估算值。

## 结论

**PTQ（per-channel 权重 + per-tensor 激活 99.9 分位）保持不变，mean AUROC 0.8346。**
QAT 共扫了 8 组配置，最好的一组（蒸馏 α=0.3）0.8335，全部 ≤ PTQ。

原因不是没调好，而是**这个模型的量化间隙只有 0.0063**：

| | bottle | hazelnut | screw | carpet | metal_nut | transistor | mean |
|---|---|---|---|---|---|---|---|
| 浮点 | 0.8923 | 1.0000 | 0.9263 | 0.5347 | 0.8421 | 0.8500 | **0.8409** |
| PTQ int8 | 0.9077 | 0.9946 | 0.9258 | 0.5268 | 0.8409 | 0.8115 | **0.8346** |

（数据源 reports/float_vs_quant.json；PTQ 行与下表同口径复测为 0.9077/0.9946/0.9261/0.5268/0.8409/0.8115）

可优化的头空间只有 0.0063，而任何一次微调对 eval 排序的扰动都大于这个量。
bottle 甚至 **int8 反超浮点**（0.9077 vs 0.8923）——在零（负）间隙的类上做 QAT 纯亏。

## 全部配置（6 类 mean，export@99.9，除注明外）

| # | 配置 | mean | 备注 |
|---|---|---|---|
| 0 | 浮点不量化 | 0.8409 | 上界参照 |
| 1 | **PTQ（现役）** | **0.8346** | per-channel + p99.9 |
| 2 | QAT 纯 CE，15ep lr5e-4 | 0.8164 | 训练中 AUROC 单调下滑 |
| 3 | QAT 纯 CE，10ep lr1e-4 | 0.8317 | 温和学习率 |
| 4 | QAT 纯 CE，10ep lr5e-5 | 0.8330 | |
| 5 | QAT + 蒸馏 α=0.3，15ep | 0.8335 | **QAT 最好成绩**，仍 -0.0011 |
| 6 | QAT + 蒸馏 α=1.0，15ep | 0.8268 | |
| 7 | QAT + 蒸馏 α=3.0，15ep | 0.8200 | |
| 8 | QAT 从零 40ep lr2e-3 + 蒸馏 1.0 | 0.8031 | 正统 QAT，最差 |
| 9 | （无训练）train 折 val 选 per-class pct | 0.8185 | 选择信号不可迁移 |
| 10 | （上界，不算数）eval 选 per-class pct | 0.8441 | 在测试集上挑超参，拒绝采用 |

蒸馏 = CE + α·MSE(量化前向 logits, 同权重浮点前向 logits)，STE 直通。
所有微调都存**验证 AUROC 最优轮**而非最后一轮。

## 分项观察

1. **bottle（间隙为负）**：PTQ 0.9077 已反超浮点 0.8923；所有 QAT 配置掉到
   0.875~0.879。零间隙上训练只能亏。
2. **transistor（唯一有头空间的类，但病根不是舍入）**：float 0.8500，
   p99.9 裁剪后 0.8115，p100 不裁剪 0.8438。蒸馏能把 CE 的 0.7229 拉回
   0.824（α=3 时 0.8271），但代价是 bottle/screw 掉 0.03。**不训练、直接
   pct=100 就有 0.8438；QAT + pct=100 反而只有 0.8083** —— 说明这里损失来自
   激活裁剪，QAT 治的是权重舍入，药不对症。
3. **从零 QAT**：carpet 0.5268→0.6538（量化噪声当正则，唯一亮点），但
   hazelnut 0.9946→0.9045、metal_nut 0.8409→0.7165，mean 0.8031 最差。
4. **val 选分位失败**：train 折上的 val AUROC（0.92~0.99）与 eval 分布脱节
   （carpet val 0.9404 → eval 0.5268），按它选 pct 反而把 mean 拉到 0.8185。
   小样本上每多调一个超参，就多一次过拟合选择的机会。
5. **训练中 AUROC 单调下滑**（CE 的 transistor 0.776→0.722）：微调在破坏
   eval 排序，不是没训够——这也是存最优轮之后仍然不达标的原因。

## 诚实的边界

- eval 集每类只有 46~89 张，0.01 量级的差异本来就在噪声内；上表任何两行
  的 0.00x 差别都不构成「显著更好」，这正是不硬凑一个更好数字的原因。
- eval 选 pct（第 10 行）能到 0.8441，但那是测试集上调参，简历上不能这么写。

## 复现

```bash
# 例：蒸馏 α=0.3（第 5 行）
python -m model.train_qat --epochs 15 --lr 5e-4 --distill 0.3 --pct 99.9 \
    --report reports/qat_report.json
python -m model.export_int8 --ckpt model/artifacts/qat_bottle.pt --cats bottle \
    --pct 99.9 --npz /tmp/q.npz --header /tmp/q.h --report /tmp/q.json
# 逐类比对 quantized_image_auroc 与 reports/quant_<cat>.json（PTQ 基线）
```

代码：model/qat.py（fake-quant + STE + 标定）、model/train_qat.py（微调/蒸馏/
从零/最优轮）、model/export_int8.py（接受带 qscale_* 缓冲的 QAT checkpoint）。
