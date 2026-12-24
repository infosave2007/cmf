# Nemotron-Labs Dory 2.0 与 cortiq

*语言：[English](DORY2.md) · [Русский](DORY2.ru.md) · **中文***

[Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) 是 NVIDIA 的循环混合模型：14 层输入层，
24 层的共享块在同一份权重上运行一到四次，再加 14 层输出层。每一层是循环混合器（Gated DeltaProduct，23 层）、不带位置的注意力（6 层）
或前馈层（23 层）。模型在 `<think>` 中推理，并能调用工具。文件：[infosave/Nemotron-Labs-Dory2.0-4B-cmf](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf)。
[Dory 1.0](DORY.zh.md) 是另一种网络，有自己的页面。

## 运行

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Nemotron-Labs-Dory2.0-4B-cmf dory2-turbo.cmf --local-dir .
CMF_GPU=cuda cortiq run dory2-turbo.cmf --prompt "Write a Rust function that reverses a list." --no-think
```

Vulkan、DX12 或 Metal：

```bash
cargo install cortiq-cli
cortiq run dory2-turbo.cmf --prompt "Write a Rust function that reverses a list." --no-think
```

| 文件 | 权重 | 大小 | wikitext-2 ppl | GSM8K（共 60 题） | 用途 |
|---|---|---:|---:|---:|---|
| `dory2-turbo.cmf` | 4 位 GPTQ，输出矩阵 8 位 | 2.36 GB | 15.15 | 53 | 与 `q4tp` 相同的权重，用于长提示词；**默认** |
| `dory2-q4tp.cmf` | 4 位 GPTQ，输出矩阵 8 位 | 2.36 GB | 15.16 | 54 | 对话的每一行都精确，提示词也走两次循环 |
| `dory2-q8_2f.cmf` | 8 位 | 4.09 GB | 14.76 | 52 | 最接近原始模型 |

困惑度：wikitext-2 test 的 12 个 512-token 窗口；f16 原始权重为 14.72。

## 服务器

```bash
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve dory2-turbo.cmf --port 8080 --host 127.0.0.1   # NVIDIA, CUDA
CMF_MAX_SEQ=131072 cortiq serve dory2-turbo.cmf --port 8080 --host 127.0.0.1                # Vulkan, DX12, Metal
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "dory2",
  "messages": [{"role": "user", "content": "Write a Rust function that reverses a list."}],
  "max_tokens": 512,
  "enable_thinking": false,
  "stream": true
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="dory2",
    messages=[{"role": "user", "content": open("report.txt").read() + "\n\nSummarize it."}],
    extra_body={"enable_thinking": False},
)
print(r.choices[0].message.content)
```

- `CMF_MAX_SEQ` 是一个请求的上下文，默认 32 768 个 token。更长的提示词会得到 HTTP 400，代码为 `context_length_exceeded`。
- `CMF_SERVE_SLOTS=N` 同时回答 N 个请求。每个请求在显卡上有自己的缓存，所有请求的行一起经过模型。默认每四个处理器线程一个，最多四个。
- `"enable_thinking": false` 要求直接回答。不写 `temperature` 时使用模型自己的采样设置。
- 接着上文的一轮只读取新的内容，长提示词封存之后也是如此：每一轮的末尾都有标记，标记保存循环状态和已封存的行。
- 接口与所有模型相同：[SERVER.zh.md](SERVER.zh.md)。

## 模式

| 选项 | 含义 |
|---|---|
| `--loops N` | 共享块运行几次，1 到 4；文件默认两次 |
| `--kv-cache per_loop\|last_loop` | 每次循环一份缓存，或所有循环共用一份：两次循环时每个 token 36 或 24 KB |
| `CMF_DORY_O1=m,w,sink,seal` | 超过 `seal` 行后使用 `m` 个地标的远场，最后 `w` 行和最前 `sink` 行保持精确 |
| `CMF_DORY_O1=off` | Turbo 文件，每一行都精确 |
| `CMF_DORY_EXACT=FILE:rows` | 选择精确行的权重，以及行数 |
| `CMF_DORY_TAIL=N` | 提示词走一次循环，最后 `N` 行走全部循环；0：所有行走全部循环 |
| `CMF_DORY_DRAFTS=N` | 一次计算最多附带几行猜测，默认 3，重复文本上最多 7；0：不猜 |
| `CMF_DORY_CUDA=0` | 在 `CMF_GPU=cuda` 下使用处理器 |

## Turbo 文件做了什么

**远场。** 超过 8 192 行后，注意力层精确保留最前 4 行和最后 3 584 行，其余压缩到每个头 32 个地标。在 CUDA 上，行在读取提示词的
过程中离开显卡，因此从 16 000 到 64 000 个 token，显存都是 3.7 GB。在 Vulkan 和 Metal 上，提示词读完后它们才离开。

**精确行。** 远场会丢失的行，靠各层自身的行为打分，得分最高的 2 048 行保持精确。藏在 40 000 个字符中、在下一轮询问的代码：直接回答
14 次中 14 次，带推理 14 次中 13 次；普通文件带推理时同样是 14 次中 13 次。

**提示词只走一次循环**，最后 256 行两次。Dory 1.0 的路由器（每个 token 一次或两次）不能沿用：Dory 2.0 的表取决于循环总数，两次循环中
第一次之后的状态无法读出。

## 数字

测试平台：NVIDIA RTX 3060（12 GB），CUDA，相应长度提示词之后的 `cortiq bench --core`。

| 提示词 token 数 | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | 回答，tok/s | **79.4** | 79.5 | 51.9 |
| | 首个 token | **0.49 秒** | 0.57 秒 | 0.57 秒 |
| | 显存峰值 | **3.37 GB** | 3.38 GB | 4.95 GB |
| 4 000 | 回答，tok/s | **76.3** | 76.4 | 50.6 |
| | 首个 token | **1.69 秒** | 2.30 秒 | 2.30 秒 |
| | 显存峰值 | **3.43 GB** | 3.45 GB | 5.02 GB |
| 16 000 | 回答，tok/s | **73.8** | 69.2 | 47.3 |
| | 首个 token | **7.7 秒** | 10.3 秒 | 10.3 秒 |
| | 显存峰值 | **3.71 GB** | 4.25 GB | 5.82 GB |
| 32 000 | 回答，tok/s | **73.2** | 61.3 | 43.8 |
| | 首个 token | **14.7 秒** | 23.9 秒 | 23.8 秒 |
| | 显存峰值 | **3.71 GB** | 5.07 GB | 6.64 GB |
| 64 000 | 回答，tok/s | **73.7** | — | — |
| | 首个 token | **28.8 秒** | — | — |
| | 显存峰值 | **3.71 GB** | — | — |

测试平台：同一块显卡，Vulkan。

| 提示词 token 数 | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | 回答，tok/s | **75.7** | 75.7 | 52.7 |
| | 首个 token | **0.59 秒** | 0.73 秒 | 0.82 秒 |
| | 显存峰值 | **2.96 GB** | 2.95 GB | 4.49 GB |
| 4 000 | 回答，tok/s | **74.0** | 73.9 | 51.9 |
| | 首个 token | **2.1 秒** | 3.0 秒 | 3.3 秒 |
| | 显存峰值 | **3.07 GB** | 3.11 GB | 4.65 GB |
| 16 000 | 回答，tok/s | **71.1** | 65.4 | 47.4 |
| | 首个 token | **9.5 秒** | 12.9 秒 | 14.3 秒 |
| | 显存峰值 | **3.71 GB** | 3.79 GB | 5.33 GB |
| 32 000 | 回答，tok/s | **71.1** | 56.0 | 42.2 |
| | 首个 token | **21.0 秒** | 28.9 秒 | 31.8 秒 |
| | 显存峰值 | **4.24 GB** | 4.46 GB | 6.01 GB |
| 64 000 | 回答，tok/s | **56.6** | — | — |
| | 首个 token | **50.4 秒** | — | — |
| | 显存峰值 | **5.28 GB** | — | — |

测试平台：MacBook Air M4（24 GB），Metal。

| 提示词 token 数 | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | 回答，tok/s | **26.9** | 26.3 | 17.3 |
| | 首个 token | **3.2 秒** | 4.3 秒 | 4.7 秒 |
| 4 000 | 回答，tok/s | **26.7** | 26.6 | — |
| | 首个 token | **12.5 秒** | 18.3 秒 | — |

RTX 3060 上同时采样多个回答，合计 tok/s，1 / 4 / 8 个请求：`turbo` 在 CUDA 上 82 / 223 / 310，在 Vulkan 上 74 / 140 / 180；`q8_2f`
为 54 / 154 / 215 和 53 / 124 / 170。

## 转换

```bash
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --local-dir bf16
cortiq convert --model bf16 --quant f16 --output dory2-f16.cmf
cortiq convert --model bf16 --quant q8_2f --output dory2-q8_2f.cmf
cortiq quantize-gptq dory2-f16.cmf --codec q4tp --calib-model dory2-q8_2f.cmf \
    --calib wiki_train.txt=0.6 --calib data_chat.txt=0.25 --calib data_code.txt=0.15 \
    --tokens 32768 --window 2048 --lambda 0.01 --output dory2-q4tp.cmf
```

循环条件只取决于第几次循环和循环总数，所以打包时只计算一次并存成表：文件少了 9200 万个参数，计算结果相同。

Turbo 文件：

```bash
python3 scripts/dory/router/dory2_rows.py prompts tokenizer.json wiki_train.txt prompts.json
python3 scripts/dory/router/dory2_rows.py fit cortiq dory2-q4tp.cmf prompts.json keep.bin
```

```bash
cortiq dory-turbo dory2-q4tp.cmf dory2-turbo.cmf --o1 32,3584,4,8192 \
    --exact-weights keep.bin --exact-rows 2048 --full-tail 256
```

## 一致性

与处理器运行同一文件相比：CUDA 和 Vulkan 的平均 KL 为 4e-7 到 5e-3（四段文本，1、2、4 次循环，24 步），Metal 不超过 2.2e-3（两次
循环）。工作记录见 `scripts/dory/JOURNAL_DORY2_2026-12-24.md`。

## 许可证

权重：[OpenMDW-1.1](https://openmdw.ai/license/1-1/)。远场是美国专利申请 No. 19/738,763 的内容，见 [PATENTS.md](../PATENTS.md)。
