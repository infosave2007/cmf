# CPU 上的 Turbo 文件：固定内存中的对话

*语言：[English](TURBO_CPU.md) · [Русский](TURBO_CPU.ru.md) · **中文***

语言模型的 K/V 随每个 token 增长，在小型服务器上会超过模型本身：SmolLM2-1.7B 的 7 000 token 提示词占 2.7 GB。带有
`o1_host` 头的文件在 CPU 上从第一个 token 到最后一个 token，每层只保留固定数量的行。在 GPU 上，同一文件使用完整的 K/V。

文件：[SLM4ALL-v1](https://huggingface.co/infosave/SLM4ALL-v1-Turbo-cmf)（135M）、
[SmolLM2-360M-Instruct](https://huggingface.co/infosave/SmolLM2-360M-Instruct-Turbo-cmf)、
[SmolLM2-1.7B-Instruct](https://huggingface.co/infosave/SmolLM2-1.7B-Instruct-Turbo-cmf)；速度与内存见各自页面。

## 运行

```bash
cargo install cortiq-cli
CMF_GPU=0 cortiq run SmolLM2-1.7B-Instruct-Turbo-q4tp.cmf --prompt-file report.txt --greedy
CMF_GPU=0 cortiq serve SmolLM2-1.7B-Instruct-Turbo-q4tp.cmf --port 8080 --host 127.0.0.1
```

| 变量 | 含义 |
|---|---|
| `CMF_O1_HOST=window,sinks,shared,own` | 本次运行使用其他大小，也适用于任何 Llama 类稠密文件（文件中没有权重时不含共享行） |
| `CMF_O1_HOST=0` | 完整的 K/V |

## 每层保留什么

| 行 | 数量 | 选择方式 |
|---|---:|---|
| 起始行 | 4 | 对话最开头的行 |
| 窗口 | 512 | 最新的行 |
| 共享行 | 256 | 行离开窗口时的评分；所有层保留相同的行 |
| 各头自有行 | 512 | 每个 K/V 头在读过很久之后仍给予该行的注意力 |

- 不做封口，也不用 landmark 代替被丢弃的内容：保留的每一行都是精确的。1 284 行以内的短对话与普通模型完全相同。
- **共享行**保存事实：数字、代码、密码。评分是每层每个 K/V 头两个数值的线性组合：该行的键离 32 个 landmark 键张成空间的
  距离，以及其值的范数，两者都取文本内的排名。被选中的行会带上它前面的 16 行和后面的 2 行，也就是说明该数字含义的词。
- **自有行**是某个头反复回看的内容。行的年龄超过半个窗口后才开始计入注意力，由滑动平均决定去留。
- 提示词每次读取 512 行，每批之后以及回答中每 64 行筛选一次，因此 2 000 token 与 8 000 token 的提示词峰值相同。
- 键和值以 f16 存储。聊天的下一轮只读取新的 token。

## 自行构建

```bash
python3 scripts/dory/router/host_feat.py cortiq model.cmf tokenizer.json wiki.txt rows.bin    # numpy, tokenizers
cortiq far-turbo model.cmf model-turbo.cmf --o1 none --cpu-rows 512,4,256,512 --cpu-weights rows.bin
```

`host_feat.py` 在维基百科文本中植入事实，通过引擎读取每行的特征，并用岭回归拟合评分：没有梯度，也不改动模型权重。三个模型的
拟合结果在 `scripts/smollm2`。`--o1 none` 让 GPU 使用完整的 K/V；`--o1 32,1800,4` 则为其加上远场，如
[Qwen3.8-27B Turbo 文件](QWEN38_TURBO.zh.md)。`cortiq ppl FILE --windows 4 --window-len 6000 --window-score-from 2000`
将保留的行与完整 K/V 进行对比。

## 限制

- 被丢弃的内容不再存在：长文本中间没有任何头回看过的名字或句子，之后无法引用。评分是用数字、代码和密码拟合的，名字的找回不够可靠。
- 适用于普通或分组注意力的稠密模型；不支持 MoE 与循环层。
