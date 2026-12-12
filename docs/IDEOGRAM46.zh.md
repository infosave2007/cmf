# Ideogram 4.6 dev

Ideogram 的开放权重文生图与图像编辑模型（[ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)）。
流水线由三部分组成：

- 93 亿参数的单流 DiT：34 层，宽度 4608，18 个 256 维注意力头，SwiGLU 12288，"三明治"式 RMS 归一化，带 tanh 门控的
  adaLN，θ 为 5·10⁶ 的三轴交错 MRoPE；
- 文本编码器为 Qwen3-VL-8B 的语言模型：最终归一化之前的 13 路残差流拼成每个 token 一个 53248 维特征；
- Flux2 VAE，32 个潜空间通道按 2×2 打包为每个 token 128 维。

采样为 12 步、无 guidance，使用随分辨率变化的 logit-normal 调度。cortiq 把整条流水线打包为一个 `.cmf` 文件。

权重采用 [Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL)，
打包后的文件属于该协议所称的 Model Derivative：

- 允许非商业使用；
- 仅在年收入低于 100 万美元时允许商业使用；
- 不允许以 Model Service 的形式提供模型。

再分发文件的人须一并传递这些条款、协议原文及其 Notice。cortiq 打包的文件不是 Ideogram 的官方发布。

## 运行

```sh
cortiq imagine image-4.6-dev.cmf --prompt "a ginger cat wearing a tiny wizard hat reading a spellbook"
cortiq imagine image-4.6-dev.cmf --prompt "make the hat bright green" --image photo.png
```

模型在结构化 JSON 描述下效果最好（见上游的
[提示词指南](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md)），普通提示词也可以使用。
提示词按原样放入参考实现的对话模板。

选项：

| 选项 | 含义 |
|---|---|
| `--height`、`--width` | 图像尺寸。每边须为 16 的倍数，范围 256 到 8192，总像素不超过 4096²，长宽比不超过 6。默认 1024²；使用 `--image` 时默认取第一张参考图的尺寸。 |
| `--image` | 用于编辑的参考图，每张参考图传一次。每张参考图用与 PIL 逐位一致的双三次重采样，调整为 32 的倍数且不超过 4096² 像素。 |
| `--no-snapback` | 保留生成的编辑结果原样。默认与参考流水线一致：编辑未改变的像素从第一张参考图恢复（模糊差异掩码、羽化距离变换、LAB 色调匹配）。 |
| `--steps` | 默认 12，即模型唯一的预设 |
| `--num-images N` | 第 i 张图使用 seed + i，文件名为 `<stem>_<i>.<ext>` |
| `--seed` | 随机种子 |
| `--hive-text-key`、`--hive-visual-key` | 安全审核，见下文 |
| `--out` | 输出路径：`.png`（默认 `out.png`）或 `.jpg` |

以下选项对本模型不适用，cortiq 会拒绝：`--cfg`、`--negative-prompt`、`--shift`、`--scheduler`、`--text-encoder`、
`--vae`、`--slg-*`、`--max-sequence-length`、`--reference-size`。

## 安全审核

Ideogram 的参考脚本用 [Hive](https://thehive.ai/) 审核提示词、每张参考图和每张输出。Ideogram 的
[安全说明](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/safety.md) 要求提供服务或再分发模型的人保留这些
过滤器，或使用同等乃至更严格的过滤器。

`cortiq imagine` 执行同样的检查，接口地址、类别和阈值与参考实现相同：

- 设置了 `HIVE_TEXT_MODERATION_KEY`（或 `--hive-text-key`）时，提示词在任何计算之前先审核；
- 设置了 `HIVE_VISUAL_MODERATION_KEY`（或 `--hive-visual-key`）时，每张参考图在生成前审核，每张生成的图在写入前审核。

被标记的提示词或图像会以退出码 2 结束运行，不保存任何文件。没有密钥时，cortiq 打印与参考实现相同的警告并继续生成。
未设置密钥时，cortiq 不向任何地方发送数据。

## 打包

```sh
hf download ideogram-ai/Ideogram-4.6-dev --local-dir Ideogram-4.6-dev --exclude "magic_prompt_lora/*" "assets/*"
cortiq imagine-pack Ideogram-4.6-dev --quant f16 --out Ideogram-4.6-dev-f16.cmf
```

| 选项 | 含义 |
|---|---|
| `--quant` | DiT 块的投影：`q8`（即 q8_2f，默认）、`f16`、`q4tp`、`raw`（源 bf16） |
| `--te-quant` | 文本编码器的投影：`q8`（默认）、`q4tp`、`raw` |
| `--dit-keep` | 无论 `--quant` 为何都保留为 q8_2f 的 DiT 投影：`layers.N`、种类（`to_q`、`to_k`、`to_v`、`to_out`、`w1`、`w2`、`w3`）或 `layers.N.<种类>`；`llm_cond_proj` 让文本特征投影保持源 bf16 |
| `--te-keep` | 保留为源 bf16 的文本编码器投影（`layers.N`、`layers.N.mlp.down_proj` 或种类，例如 `down_proj`）；默认 `layers.6.mlp.down_proj`，`none` 表示都不保留 |
| `--no-source-sha` | 不把源分片的哈希写入文件头 |

其余张量的打包方式：

- **保留源 bf16**（每步或每张图只运行一次，体积无关紧要）：adaLN、时间 MLP、`adaln_proj` 和最终调制。
- **q8_2f**：`llm_cond_proj`（53248 → 4608，每个提示词运行一次），基础编解码器为 16 位时除外。
- **f32**：归一化权重、偏置和指示嵌入。
- **不打包**：Qwen3-VL 的视觉塔，本流水线从不运行它。

`--te-keep` 的默认值来自文本编码器：Qwen3-VL 第 6 层的 MLP 会写出几个大小约 13 000 的通道（在它之前最大值为 66）。
在 q8 下，它的 `down_proj` 会让之后每个抽头的其他通道产生其自身大小 6–30% 的误差；将其保持为 bf16 只让文件增加 0.05 GB。

## 编解码器选择

在同一噪声下与 fp32 参考对比，12 步，1024²，CUDA：

- **DiT。** 使用参考实现自己的文本特征时，f16 DiT 与 fp32 的一致度为 57.0 dB，q8_2f DiT 为 29.3 dB。q8_2f 的误差分布
  在全部 34 层中，以 MLP 和 `to_v`/`to_out` 最多：首尾各两层改为 bf16 没有收益，整个 MLP 改为 bf16 在 256² 下为 36.9 dB。
- **文本编码器。** q8 加上 bf16 的第 6 层 `down_proj`，使整个 f16 文件达到 38.0 dB。torch 自身的 bf16 运行与其 fp32
  运行相差 38.6 dB。
- **速度。** 在 RTX PRO 6000 上，两种 DiT 编解码器每个 1024² 步通过 CUDA 都是 0.38 秒，通过 Vulkan 为 0.68–0.70 秒。
  在 12 GB 显卡上 f16 DiT 放不下，需要流式加载：限制为 11 GB（`CMF_GPU_VRAM_MB=11000`）的 A100 通过 CUDA 每步 2.75 秒。
- **整张图像。** 同一显卡、f16 文件、详细的 JSON 描述（250–520 个词元）、12 步：通过 CUDA 为 7.4–7.9 秒，通过 Vulkan 为
  13.0–13.8 秒，其中文本编码器分别占 0.9 秒和 1.1 秒。CPU 核心从 48 个减到 8 个时为 8.1 秒和 14.3 秒。
  q8_2f 文件通过 CUDA 为 6.7–7.2 秒；同一显卡限制为 8 GB 和 6 GB（`CMF_GPU_VRAM_MB`）时为 8.6 秒和 9.3 秒。

打包器在三处改变布局：

- **q/k 行。** 在每个头内重排 `to_q`/`to_k` 的行以及 `norm_q`/`norm_k`，使维度 (j, j+128) 变为 (2j, 2j+1)。参考实现
  rotate-half 形式的 RoPE 由此变成引擎内核使用的相邻对形式，q·k 保持不变。
- **VAE 编码器。** `quant_conv` 以 f64 精度并入编码器的 `conv_out`，并截取流水线唯一读取的 32 个均值通道。
- **旋转表。** 文件中存放参考实现的 f32 旋转表。torch 以 f32 计算的 `1 / 5e6 ** (arange(0, 256, 2) / 256)` 与 libm 的
  f32 表在 128 项中有 20 项不同，与由 f64 舍入得到的表有 34 项不同。

## 设备

- **CPU。** 所有阶段都可在 CPU 上运行，这是参考路径。
- **GPU 上的文本编码器。** 全部 36 层在 CUDA、wgpu 和 Metal 上作为一条链运行，13 个隐藏状态留在显卡上，最后一起取回。
  投影可以任意混合 q4tp、q8_2f、q8_row、f16 和 bf16。权重通过一层大小的 f16 平面流式加载，因此编码器约需 1 GB 显存。
  与使用精确 q8 乘积的主机相比，任一隐藏状态中最差词元的差异为 0.05–0.6%。512 个词元通过 CUDA 需 0.8 秒，
  在 48 个 CPU 核心上需 9.9 秒。
- **GPU 上的 DiT。** DiT 块通过 Lumina 和 Z-Image 共用的整块入口运行：
  - CUDA（`CMF_GPU=cuda`）读取 q8_2f/q8_row/q4tp/f16 平面，每个权重各用自己的编解码器，因此混合编解码器的整栈也能运行。
    放得下时，一步的全部 34 个块的权重都留在显卡上，其余部分流式加载；
  - wgpu（`CMF_GPU=wgpu`：Vulkan、DX12、Metal）对整个堆栈读取 q4tp/q4t，或以任意组合读取 q8_2f/q8_row/f16；
    各行从第一个块到最后一个块都留在显卡上，显卡放不下的权重在各自调用时上传。有矩阵单元时（NVIDIA 的 16×16、Apple 的 8×8）
    投影在矩阵单元上计算，在 NVIDIA 上宽 256 的注意力头也是如此；其他显卡使用分块 f32 GEMM，慢数倍；
  - Metal 读取 q4tp/q4t/q8_2f/q8_row/f16，每个权重各用自己的编解码器，每次调用一个块。在 1024² 下，基础版 M4
    每块 1.0 秒，其 CPU 为 2.4 秒。
- **在主机上。** 文本特征的投影（每张图像一次：48 核 0.3–0.45 秒，8 核 0.8 秒）、嵌入和最终层。
- **VAE。** 解码器走与其他 Flux VAE 模型相同的设备路径。
- **阶段之间。** 每个阶段在下一阶段开始前释放自己在设备上的权重，因此 12 GB 显卡上 VAE 也有空间。

| 变量 | 作用 |
|---|---|
| `CMF_IDEOGRAM_PROF=1` | 打印各阶段和各步耗时，以及运行文本编码器和 DiT 块的后端 |
| `CMF_IDEOGRAM_TRACE=<dir>` | 原始 f32 转储：`tokens`、`feats`、`ref_tokens`、`v_k`、`z_k`、`image_raw` |
| `CMF_INIT_LATENT=<raw f32 [n_img,128]>` | 注入初始噪声，例如参考实现的 `torch.randn` |
| `CMF_IDEOGRAM_FEATS=<raw f32 [L,53248]>` | 跳过文本编码器 |
| `CMF_IDEOGRAM_GPU=0` | DiT 在 CPU 上运行 |
| `CMF_IDEOGRAM_BLOCKWISE=1` | CUDA：每个块调用一次，而不是常驻整栈 |
| `CMF_IDEOGRAM_CHAIN=0` | wgpu：每个块之后各行都返回主机 |
| `CMF_DIT_COOP=0` | wgpu：使用 f32 GEMM 和注意力，而不是矩阵单元 |
| `CMF_IDEOGRAM_TE_GPU=0` | 文本编码器在 CPU 上运行 |
