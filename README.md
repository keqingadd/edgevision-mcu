# EdgeVision-MCU：把缺陷检测模型搬到 Cortex-M4（INT8 + 真固件 + Renode）

[![CI](https://github.com/keqingadd/edgevision-mcu/actions/workflows/ci.yml/badge.svg)](https://github.com/keqingadd/edgevision-mcu/actions/workflows/ci.yml)
![INT8](https://img.shields.io/badge/quant-int8%20per--channel-blue)
![weights](https://img.shields.io/badge/weights-3.2%20KB-success)
![AUROC](https://img.shields.io/badge/int8%20AUROC-0.8346%20(6%E7%B1%BB)-brightgreen)

一条链路走完：**PC 上训练 → 量化成 int8 权重表（3.2 KB）→ 纯 C 推理内核 → 交叉编译出 STM32F4 固件 → Renode 里跑真 ELF，串口回报判定结果**。
没有 GPU、没有框架运行时、没有操作系统：目标板 RAM 只有 128 KB，Flash 1 MB，C 内核全部用整数乘加。

```
MVTec 图片 ──► Python 训练（96×96 灰度，中心 50% ROI）
                     │
                     ▼
   export_int8.py ──► core/model_data.h（3264 B 权重 + 160 通道 requant 表）
                     │
                     ▼
   firmware（startup + 寄存器级 USART/GPIO + 帧解析 + 推理）
                     ──► build/firmware.elf（text 7.9 KB / bss 85.8 KB）
                     │
                     ▼
        Renode 虚拟 STM32F4 ──► 串口：RES seq=… score=… v=… grid=…
```

## 1. 实测数据

推理内核与 Python 参考实现**逐位一致**（`tests/test_reference_vs_c.py`：把 `core/` 编成 x86 动态库，同一张图喂进去，logits 与 4×4 热力图网格完全相等）。下列 AUROC 都用同一套确定性划分算出来（float 与 int8 同图同标签，可比），int8 分数用固件 `model_score` 的口径（`reference.score(diff, off)`，裁下界），复算命令 `python tools/eval_float_vs_quant.py`：

| 类别 | 浮点 AUROC | int8 AUROC | 评估样本（其中缺陷） |
|---|---|---|---|
| bottle | 0.8923 | **0.9077** | 46（26） |
| hazelnut | 1.0000 | **0.9946** | 68（28） |
| screw | 0.9263 | **0.9261** | 89（48） |
| carpet | 0.5347 | **0.5268** | 64（36） |
| metal_nut | 0.8421 | **0.8409** | 60（38） |
| transistor | 0.8500 | **0.8115** | 76（16） |
| **6 类均值** | **0.8409** | **0.8346** | 403（192） |

- 权重 **3264 字节**（160 个输出通道的 requant 表另占 1280 字节）、参数 **3266**、单帧 **1.05 MMAC**、固件 text **7.9 KB**、静态 RAM **85.8 KB / 128 KB**（全部 .bss，没有 malloc）。
- 量化后 6 类均值只掉 **0.006**；bottle 甚至比浮点高 0.015（99.9 分位标定把极端像素裁掉了，反而更好分）。
- 唯一明显掉的是 **transistor 0.8500 → 0.8115**：它的缺陷是细长划痕，99.9 分位把最大的那些激活裁掉后，细线上的差异也被削平。
- 15 类云端 PatchCore 的 image AUROC 是 0.9540（另一个仓库），**两者不可直接比较**：这边是 6 类、96×96 灰度、单类 3 KB 模型、无记忆库。简历里应写成「把 0.95 级的云端方案压到 3 KB 权重、能在 128 KB RAM 的 MCU 上跑，代价是 6 类均值 0.83」这种成本/精度权衡，而不是并列排名。

### 调参过程（同一套划分，逐步修）

| 版本 | bottle | hazelnut | screw | carpet | metal_nut | transistor | 均值 |
|---|---|---|---|---|---|---|---|
| per-tensor 权重 + max 标定 + 零填充补 −128 | 0.7365 | 0.9920 | 0.9202 | 0.5486 | 0.8056 | 0.8531 | 0.8093 |
| **修零填充（补 0）+ per-channel 权重** | 0.8500 | 1.0000 | 0.9271 | 0.5427 | 0.8361 | 0.8438 | 0.8333 |
| **再改激活 99.9 分位标定（最终）** | 0.9077 | 0.9946 | 0.9261 | 0.5268 | 0.8409 | 0.8115 | 0.8346 |

三步里最大的一步不是量化技巧，而是**零填充补错了值**：输入按 `x*127` 归一化，实数 0 对应 q=0，固件却按 −128 补边（相当于给图像外面加了一圈纯黑边），bottle 白掉 0.17 AUROC。这个 bug 是靠 `_diag_quant` 式的消融（浮点 / 只量化权重 / 只量化激活 / 都量化）定位的：只量化权重时 AUROC 与浮点完全相同，说明权重不是瓶颈。

Renode 里喂真实 MVTec 图片（`python -m host.run_demo --cat bottle --per-kind 2`，阈值 37088）：

| 样本 | 分数 | 判定 |
|---|---|---|
| good/000.png | 9407 | 正常 |
| good/001.png | 7155 | 正常 |
| broken_large/000.png | 61975 | 缺陷 |
| broken_large/001.png | 533855 | 缺陷 |
| broken_small/000.png | 299667 | 缺陷 |
| broken_small/001.png | 466162 | 缺陷 |
| contamination/000.png | 10174 | 正常（**漏检**） |
| contamination/001.png | 36240 | 正常（**漏检**，差 848 到阈值） |

良品均值 8281，缺陷均值 234679。漏掉的两张都是「污染」——弥漫性弱缺陷，在 96×96 分辨率、中心 ROI 裁剪和 3 KB 权重下本就分不出来，不是偶发。

## 2. 一条命令

```bash
# 1) 交叉编译固件（ARM GCC 15.2.1）
make firmware            # → build/firmware.elf，text 7.9 KB / bss 85.8 KB

# 2) 主机侧测试（协议 + C/Python 逐位对比）
make test-fast           # 7 passed

# 3) Renode 里跑真固件喂真实图片（需要 Renode 1.17.1 + MVTec 数据）
make demo

# 4) 重新量化（训练完一类之后）
python -m model.export_int8 --ckpt model/artifacts/cls_bottle.pt --cats bottle \
    --header core/model_data.h --npz model/artifacts/quant_bottle.npz
```

Renode 不在 PATH 时用 `RENODE_PATH` 指过去；MVTec 数据用 `MVTEC_DATA` 指到含 `bottle/` 的目录。

## 3. 串口协议（与 `firmware/camera.c` 状态机逐字节对应）

下行（相机 → MCU），192×192 灰度：

```
AA 55 | len(u16) | seq(u16) | w(u8) | h(u8) | payload(len) | crc16(u16)
```

CRC16-CCITT（poly 0x1021，init 0xFFFF）覆盖 seq/w/h/payload，不覆盖帧头与长度；波特率 921600（Renode 的 UART 按 BRR 限速，115200 传 36 KB 要 3.2 s）。

上行（MCU → 主机）：

```
RES seq=7 score=61975 thr=37088 v=1 grid=0f,15,…
```

`score = logits[1]-logits[0]-OFF`（下界截到 0），`v = score >= thr`，`grid` 是 4×4 热力图（通道 + 3×3 空间取最大，用来定位异常区域）。

## 4. 目录

```
core/           纯 C 推理内核（无 libc 依赖）
  quant.h       int8 requant：int64 乘 + 四舍五入 + 算术右移 + clip（per-channel 版 ev_rq_c）
  model.c       conv1/dwconv/pwconv/全局 max/fc，权重与 requant 表来自 model_data.h
  model_data.h  由 export_int8.py 生成（3264 B 权重 + 160×2 的 requant 表）
  preprocess.c  2×2 均值下采样（固件改走 ROI 后不再调用，保留给主机对比）
firmware/       寄存器级 STM32F4 固件
  board.c       USART1/2、GPIO AF7、RCC 时钟（不依赖 HAL/LL）
  camera.c      11 态帧解析 + CRC16 + 只缓存中心 96×96 ROI + 推理 + 上报
  startup.c     向量表、.data 拷贝、.bss 清零、memcpy/memset
  linker.ld     FLASH 0x08000000 1 MB / RAM 0x20000000 128 KB
host/           PC 侧：协议编解码、Renode 会话、真实图片转帧、演示脚本
model/          Python：训练、量化导出、与 C 逐位一致的参考实现
tests/          pytest：协议 / C-Python 逐位 / Renode 端到端（slow）
```

## 5. 量化口径

- **权重 per-channel 对称 int8**：每个输出通道单独算 `sw[c] = max|w[c]|/127`，通道内动态范围小，bottle 这类「缺陷 logit 差能到 70 万、良品只有几千」的类别收益最大。每个输出通道折成一对 `(mult, shift)`，C 侧存成 `ev_requant RQ_C1[16]` 这样的数组，`ev_rq_c(acc, q, c)` 取 `q[c]`。
- **激活 per-tensor**，但 scale 用全部标定图**所有像素的 99.9 分位**，不是 max：max 会被单个极端像素拉高整层刻度，绝大多数像素挤在 ±3 个台阶里。p99.9 让 bottle 从 0.850 涨到 0.908；代价是 transistor 的细长缺陷被裁掉，0.844 → 0.812。
- requant 全程 `int64_t` 承接中间结果，避免 `acc * mult` 溢出；fc 的 bias 按该通道权重 scale 折成 int32。
- 卷积权重导出时重排成 `[Cout][9][Cin]`；**depthwise 必须按通道取权重**（`w[c][k]`），这条一开始写错成「按输出通道 × 9 × cin 偏移」，16 通道时读到别的通道，logits 差 2.4 倍、热力图全是 110 —— 逐位对比测试就是用来抓这个的。

## 6. 踩过的坑（都留在代码注释里）

1. **int8 零填充要补 0，不是补 −128**：输入按 `x*127` 归一化时 0 就是实数 0；补 −128 等于给每帧加一圈黑边，bottle AUROC 0.892 → 0.725（浮点也照掉）。用「只量化权重 / 只量化激活」的消融才定位到它。
2. **depthwise 权重布局**：见上。C 与 Python 逐位对比是唯一能快速定位这类错误的手段。
3. **per-channel requant 后 `#define` 换成数组**：`ev_rq(acc, (ev_requant)EV_RQ_C1)` 的复合字面量写法在单值时可用，改成 `ev_requant RQ_C1[16]` 后必须传指针并按通道索引，否则每个通道用同一个 scale，等于没改。
4. **`#define EV_RQ_C1 { mult, shift }` 不能直接当函数实参**：必须写 `(ev_requant)EV_RQ_C1`，否则报 `expected expression before '{' token`。
5. **freestanding 没有 `size_t`**：`-nostdlib -ffreestanding` 下要显式 `#include <stddef.h>`。
6. **MinGW 按 ANSI 代码页解析自身路径**：工具链装在含中文的目录时链接器找不到 `crt*.o` 与 `-lmsvcrt`；复制到 `C:\mingw64real`、DLL 输出到纯 ASCII 临时目录才通。ARM GCC 反而没问题。
7. **`hash(str)` 每次进程启动都变**：训练/评估的缺陷划分跟着变，同一模型两次导出 AUROC 能差 0.1。改用 `zlib.crc32(cat)` 固定划分后数字才可复现。
8. **固件里 `model_forward` 返回 0 不是分数**：早期把返回值当 score 上报，所有样本都是 0 分；正确写法是 `model_forward(...)` 后用 `model_score(logits)`。
9. **Renode 的 UART 会按 BRR 限速**：波特率不改，单帧要 13.6 s；改 921600 后整帧 1.6~2.3 s。

## 7. 局限（写给自己，也写在简历外）

- **只用仿真，没有实体板子**：Renode 的 1.6~2.3 s/帧是「模拟器 + 串口 36 KB 传输」的开销，**不代表 MCU 真实算力**；真机上 1.05 MMAC 在 168 MHz M4 上理论在毫秒量级，但我没有实测硬件，所以不写具体毫秒数。
- 只覆盖 6 类；carpet 基本不可用（浮点也只有 0.53），contamination 这类弥漫性弱缺陷会漏。
- 激活仍是 per-tensor；per-channel 激活不可直接做（相邻层 scale 不可分离），要上就得换 QAT 或每层双 scale。**QAT 已做过 8 组消融（纯 CE / 蒸馏 α0.3~3 / 从零 / lr 扫描）全部没打过 PTQ**——本模型量化间隙只有 0.0063（浮点 0.8409 → int8 0.8346），bottle 甚至 int8 反超浮点，见 [reports/qat_ablation.md](reports/qat_ablation.md)；等激活也要 per-channel 或降到更低 bit 时再上。
- 训练集与评估集来自同一批采集条件（MVTec 单类），跨产线迁移未验证。

## 8. 简历两行（合并进 MVTec 那条）

> 训练 6 类缺陷分类小 CNN（3.3 K 参数），做 per-channel int8 量化（3.2 KB 权重 + 每通道 requant 表），用纯 C 写推理内核并与 numpy 参考实现逐位对齐，交叉编译为 STM32F4 固件（text 7.9 KB、RAM 85.8 KB、1.05 MMAC/帧），在 Renode 跑真 ELF 完成「串口收图 → 推理 → 判定上报」闭环；6 类 int8 AUROC 0.835（浮点 0.841），并用消融定位出零填充与激活标定的两处精度损失。

## 9. CI

- `host-tests`：装 `gcc-arm-none-eabi` → `make firmware` → `pytest -m "not slow"`（协议 + C/Python 逐位）→ 上传 HTML 报告。
- `renode-e2e`：下载 Renode 1.17.1 → 编译 → `pytest tests/test_renode_e2e.py -m slow`（无数据集时用合成帧，只验证协议与取值范围）。
