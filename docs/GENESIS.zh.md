# Metric genesis：`cortiq genesis`

在浮点教师模型的指导下训练 q4tp / q2tp 文件中已有的 f16 字段：每一行的 `lo` 与 `step`，以及 RMSNorm
增益；码值保持不变。输出文件的大小、格式不变，使用相同的内核。这是 `tools/quant/metric_refit.py` 的 Rust
移植版。2026 年 11 月 30 日在 MiniCPM5-2B 上测得。

[English](GENESIS.md) · [Русская версия](GENESIS.ru.md)

## 结果

MiniCPM5-2B q2tp（gate/up 为 2 比特，其余线性层为 q4tp），每一行的文件都是 1 314 231 679 字节。困惑度在
WikiText-2 test 上测量，160 个 512 token 的窗口。Genesis：256 个 512 token 的训练窗口，一个 epoch = 32 步，
两行使用相同的预算。

| 文件 | 困惑度 | 变化 |
|---|---|---|
| 普通 GPTQ q2tp | 28.431 | — |
| + genesis | 23.955 | −15.75 % ± 1.26（160 个窗口中 160 个更好） |
| [通道缩放 + 码值精修](Q2TP_SCALE_REFINE.zh.md) | 26.426 | −7.05 % ± 1.20 |
| + genesis | 23.214 | −18.35 % ± 1.45；相对“普通 + genesis”为 −3.09 % ± 0.60 |

区间为成对窗口上的 95 % 区间；通过每个文件的 q8_2f 副本评分（`requant --quant tiled-q8_2f`）。genesis
之后，通道缩放保留了约 45 % 的收益。两次训练在最后一步仍在改善。

## 原理

分块张量第 `r` 行第 `g` 组的权重为 `code · 2^(lo_r + k_rg · step_r)`，`k_rg` 为该组的档位。Genesis 以 log2
为单位、从 0 开始学习：

```
lo_r   += a_r                    行增益
step_r += b_r   (b_r ≥ −step_r/2) 各组档位之间的倾斜
γ_c     = (γ_c + o) · 2^(n_c) − o   每个 RMSNorm 增益（零中心归一化 o = 1）
```

损失为教师 top-64 个 token 加一个尾部桶上的 KL(教师 ‖ 学生)。设当前权重为 `W`、其梯度为 `dW`：

```
∂L/∂a_r = ln2 · Σ_j dW_rj · W_rj
∂L/∂b_r = ln2 · Σ_g k_rg Σ_{j∈g} dW_rj · W_rj
∂L/∂n_c = ln2 · (γ_c + o) · ∂L/∂γ_c
```

`dW` 只在这次归约期间存在。Adam (0.9, 0.99)，8 步预热，余弦衰减到 0.1×，学习率 1e-3（`b` 为其 1/16）。
每一步之后就地重新缩放 f32 副本，因此每次前向都看到文件解码后的权重。写出留出集 CE 最低的检查点。之后
重新打开写出的文件，在留出窗口上评分；在 MiniCPM5 上与训练值相差不超过 5e-4 nat。

## 命令

```bash
CMF_PPL_IDS_OUT=train.ids cortiq ppl MODEL.q8_2f.cmf --file train.txt --windows 1 --window-len 8
CMF_PPL_IDS_OUT=held.ids  cortiq ppl MODEL.q8_2f.cmf --file held.txt  --windows 1 --window-len 8

CMF_GPU=0 CMF_BAKE_MATS_LAYERS=0 cortiq genesis MODEL.q2tp.cmf --teacher MODEL.f16.cmf \
  --train-ids train.ids --held-ids held.ids --train-windows 256 --held-windows 24 \
  --epochs 1 --bs 8 --mb 4 --teacher-cache teacher/ --output MODEL.q2tp.genesis.cmf --report genesis.json
```

教师的 top-K 只计算一次并缓存在 `--teacher-cache` 中，同一模型的下一个学生会跳过这一步。`--no-step` 只训练
`lo`，`--no-norm` 冻结归一化层。

## 限制

- 仅限 llama 系列的稠密全注意力模型（llama、mistral、MiniCPM5、qwen2/3）。GDN 混合模型、带输出门控的注意力
  和循环堆叠会被拒绝。不是 q4tp / q2tp 的线性层保持冻结，嵌入和输出头也一样。
- 仅 CPU。整个 f32 副本常驻内存：2B 模型约 11 GB。在 M4 MacBook（24 GB）上，8 × 512 token 的一步耗时
  130–155 秒。
- 只在一个模型、WikiText 校准和较短预算（32 步）下测量。Python 工具用 256 步得到 22.48（从 27.76）；
  更长的训练在这里未测试。

## 代码

`crates/cortiq-engine/src/genesis.rs`（训练），`crates/cortiq-cli/src/genesis_cmd.rs`（命令、教师缓存、
写出）。测试 `crates/cortiq-engine/tests/genesis_grad.rs` 通过整个小模型，用中心有限差分检验 `a`、`b`、`n`
的梯度。
