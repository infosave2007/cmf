# 在 cortiq 上运行腾讯 Hy4-flash 与 Hy4.1-flash

*语言：[English](HY4.md) · [Русский](HY4.ru.md) · **中文***

[Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) 共有 2200 亿参数，每个词元激活 120 亿。41 个稀疏前馈层各从 512 个专家中选 16 个；
30 个注意力层只看最近 512 个位置，12 个层通过索引从整个上下文中选出 2048 个位置；另有四层读取双词和三词表（Engram，640 亿参数）。
文件中包含模型自带的五层草稿网络（DFly2.1）和视觉塔。
文件：[infosave/Hy4.1-flash-cmf](https://huggingface.co/infosave/Hy4.1-flash-cmf)。
[Hy4-flash](https://huggingface.co/infosave/Hy4-flash-cmf) 的文件使用同一套代码。

## 运行

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Hy4.1-flash-cmf hy4.1-flash-q4tp.cmf --local-dir .
CMF_GPU=cuda cortiq run hy4.1-flash-q4tp.cmf --prompt "用 Rust 写一个反转列表的函数。" --no-think
CMF_GPU=cuda cortiq run hy4.1-flash-q4tp.cmf --prompt "图表说明了什么？" --image chart.png
```

Vulkan、DX12 或 Metal：执行 `cargo install cortiq-cli`，命令相同，去掉 `CMF_GPU=cuda`。

@FILES@

**内存。** 文件以内存映射方式打开，不会整体载入。显卡上存放注意力部分以及能放下的专家，其余专家留在主机内存，被选中时经总线传输。
Engram 表（63 GB）从页缓存读取：每个词元需要 128 次小块读取，因此首次回答之后，引擎会在后台把表读入空闲内存。
若主机没有 64 GB 空闲内存，表会留在磁盘上，此时应使用 NVMe 磁盘。

## 服务器

```bash
CMF_GPU=cuda cortiq serve hy4.1-flash-q4tp.cmf --port 8080 --host 127.0.0.1   # NVIDIA，CUDA
cortiq serve hy4.1-flash-q4tp.cmf --port 8080 --host 127.0.0.1                # Vulkan、DX12、Metal
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "hy4.1-flash",
  "messages": [{"role": "user", "content": "用 Rust 写一个反转列表的函数。"}],
  "max_tokens": 512,
  "enable_thinking": false,
  "stream": true
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")

# 聊天；思考内容与回答分开返回，位于 `reasoning_content`
r = client.chat.completions.create(
    model="hy4.1-flash",
    messages=[{"role": "user", "content": "天空为什么是蓝色的？用三句话回答。"}],
)
print(r.choices[0].message.content)

# 编程智能体使用的 Responses API
r = client.responses.create(model="hy4.1-flash", input="一个 Rust crate 需要哪些文件？")
print(r.output_text)
```

- 模型默认会思考。`"enable_thinking": false`（或 `"reasoning_effort": "no_think"`）要求直接回答。
  如果思考将耗尽全部额度，会被提前结束：`max_tokens` 的四分之一（最多 4096）留给回答。
- 工具调用和图片（`image_url`，data URL 或链接）在所有接口上可用，接口列表见 [SERVER.zh.md](SERVER.zh.md)。
- `CMF_MAX_SEQ` 是单个请求的上下文，默认 32768 个词元，最大 1048576。更长的提示会返回 HTTP 400，代码为 `context_length_exceeded`。
- `CMF_SERVE_SLOTS=N` 同时回答 N 个请求，默认四个。在 CUDA 上，它们的下一个词元和草稿合并为共同的批次通过模型，每批最多 16 行。不设置时，服务器按权重之外的剩余显存决定数量（最多四个），并在启动时说明：
  默认上下文下，每个对话在 CUDA 上占 2.7 GB，在 Vulkan 上约占 7 GB。
- 如果显卡在回答过程中失效，请求以错误结束。
- CUDA 上 `q2tp` 需要 12 GB 显存，`q4tp` 需要 16 GB：更小的显卡放不下一层专家，计算会转到处理器。
- Vulkan 需要 16 GB 或更大的显卡：注意力、一个对话的缓存以及传输中的一层专家共占 14 GB。

## 选项

| 选项 | 含义 |
|---|---|
| `CMF_GPU_VRAM_MB=N` | 进程可占用的显存（Vulkan：权重可占用的显存） |
| `CMF_HY4_SPEC=0` | 不使用草稿 |
| `CMF_HY4_DRAFTS=N` | 一次校验最多带上的猜测词元数 |
| `CMF_HY4_DFLY=0\|1` | 关闭或开启文件自带的草稿网络；显卡放得下五分之一的专家时自动开启（`q2tp` 24 GB 起，`q4tp` 32 GB 起），仅限 CUDA |
| `CMF_HY4_SHARED=0` | CUDA：各对话轮流计算，不合并为共同的批次 |
| `CMF_HY4_WGPU_STAGE=0` | Vulkan、DX12：读入提示时直接读取系统内存中的专家，而不是把整层专家复制到显卡 |
| `CMF_HY4_ENGRAM_WARM=0` | 不预先把 Engram 表读入内存 |
| `CMF_HY4_PROMPT_CHUNK=N` | 每次处理的提示行数：CUDA 32 GB 以上为 2048，否则 512 |

## 测量结果

@NUMBERS@

## 转换

```bash
cortiq convert --model Hy4.1-flash --output hy4.1-flash-q4tp.cmf --quant q4tp
```

来源是官方发布的 bf16 检查点（440 GB），逐个分片读取。`q4tp`：专家 4 位，其余 8 位。`q2tp`：专家的 gate 和 up 矩阵 2 位，
down 矩阵及其余部分 4 位。Engram 表保持模型读取时的形式：FP8，每行一个缩放系数。

## 与原模型的一致性

视觉塔输出与参考实现一致（最小余弦相似度 0.99996）。主干网络与未压缩权重逐层经过参考算法得到的结果做了对比。

**在这里，英文原始文本上较低的困惑度并不代表移植正确。** 模型的每个注意力层都有一个学习得到的“汇点”。去掉滑动窗口层的汇点，
未压缩模型在 WikiText-2 的 1024 个词元上得到 6.9；按腾讯自己的代码保留汇点则是 18.1。HumanEval 的结论相反：`q2tp` 保留汇点时解出
164 题中的 153 题，去掉后为 143 题。cortiq 0.9.69 之前的版本在 CUDA 上从对话的第 576 个位置起会丢失它们，Vulkan 上一直保留。
此外，稀疏层索引的两个矩阵以前在 CUDA 上以 8 位保存，超过 2,048 个位置后选出的位置与模型不同；现在按文件中的原样使用。
`tests/hy4_card.rs` 用一个随机小模型对比显卡与处理器的结果。

## 许可证

权重归腾讯所有，遵循 [Tencent Hy License](https://huggingface.co/infosave/Hy4.1-flash-cmf/blob/main/LICENSE)。
