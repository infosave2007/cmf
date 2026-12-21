# Embryo 聊天模型的组装方式

一个封存的 Embryo 基因组、与之并列的知识记录，以及选择记录的共振路由器。所有步骤都在 `scripts/embryo/` 中。

## 训练（GPU）

命令见[英文版](EMBRYO_CHAT.md#training-gpu)：`build_brief_mix.py` 把每个回答截断为最前面的几句，`sft-prepare --seq 256`，然后 `sft --replay-fifths 2`（3/5 聊天记录加 2/5 原始文本窗口，基础模型继续学习）。在 24 GB 的 Mac 上一次只运行一个训练进程。

聊天训练会削弱长距离记忆。修复不触及网络其余部分：`birth --train-only layers.3.attn,layers.7.attn` 只在带检索任务的原始文本窗口上训练锚点层，其他张量和路由描述符逐字节不变。

## 组装

`scripts/embryo/assemble_chat.sh <ckpt> <dir>` 导出带聊天模板和文件内采样默认值的封存（`DTYPE`，发布版为 q8_2f）基因组（`--chat`、`--sampling`），构建记录，在 GPU 上计算 φ 并拟合路由器。`scripts/embryo/eval_chat.sh <dir>` 运行各项门槛检查。

## 路由器

`router.phi.pool = key_span`。引擎在消息中找到表键，并对 φ 层之后的隐藏状态做池化：φ = unit(unit(键词元的均值) + α·unit(消息其余部分的均值))。每条记录是一个独立子空间（均值加前 k 个主方向）；请求进入重构误差最小的记录，前提是它比主干子空间好出一个裕度。只有表中含该键的记录才是候选，没有键的消息直接交给主干，不做 φ 前向。

既没有键也不是追问的消息，按整条消息的 φ 在两个子空间（`router.keyless`）之间判断：询问具体事实的问题与普通对话。询问事实的问题转到 `dontknow` 记录并如实回答，因为网络本身不掌握事实；闲聊、任务和建议交给网络。`--keyless` 记录用第一条的卡片回答。

前一轮提到键、当前消息没有键时（追问），按 φ = unit(unit(前一轮的键词元) + `followup_alpha`·unit(当前消息)) 和 `followup_margin` 判断，使用自己的独立子空间（`router.followup`）：关于该记录的追问与前面带同一键的无关消息。第一轮的子空间没有见过这种形式，普通追问的通过率只有 1–2 %。仅适用于带字段的卡片。

用于拟合的通用集合必须包含日常语句中出现表键的提示，并按键限量，否则一个高频词会占满主干子空间。

## 任意措辞的现成回答

`cortiq lookup-topics` 添加不需要键的回答：模型是谁、由谁创建、能做什么。每个主题的每种语言是一条无键记录，拥有用示例问题拟合的独立子空间。消息进入重构误差最小的类别，该记录逐字返回自己的卡片。

```bash
cortiq lookup-topics base.cmf --cards cards.json --prompts rows.jsonl --prefix about --out trial.cmf
cortiq route-eval trial.cmf --prompts-jsonl general.jsonl --expect backbone --include-quarantine --json > gate.json
cortiq lookup-topics base.cmf --cards cards.json --prompts rows.jsonl --prefix about --gate gate.json --out model.cmf
```

`cards.json` 的格式是 `{"who": {"en": "I am …", "zh": "我是…"}}`。示例行是 `{"prompt": "你是谁", "lang": "zh", "topic": "who"}`；带系统消息时再加 `"system"`。没有卡片的主题是对照：只是看起来相似的消息（`谁发明了电话`），仍由网络回答。发给其他角色的消息（`你是海盗船长。`）应使用单独的主题，否则这些回答会盖过该角色。

如果请求带有系统文本，请指定该主题：`--roles role`。此时只按问题本身选择回答；当整个请求最接近角色类别时，不给出现成回答。普通系统文本（`请简短回答。`）之后的消息也需要一个没有卡片的主题。否则起决定作用的是更长的系统文本，而不是问题。

示例应当：每个短语只属于一种语言，并包含人们真实的写法（没有标点、问题前带问候）。第一次构建处于隔离状态；同一构建通过的检验才会启用这些记录。以这种方式回答的对话，网络之后不会再看到。

## 发给技能的请求想要什么

会调用函数的技能可以带上其请求的种类：查看、添加、标记完成、闲聊等。每个种类是 CMF 中的一个独立拓扑，由示例语句拟合；没有词表，也不需要训练。

```bash
cortiq request-kinds base.cmf --skill hermes --phrases phrases.jsonl --grants add,done,drop,edit,file,yes --rank 64 --target 0.01 --admit 0.064 --out trial.cmf
cortiq request-kind trial.cmf --skill hermes --messages messages.jsonl     # 离线读取每条消息
cortiq serve trial.cmf --request-kinds                                     # 默认关闭
```

一条语句为 `{"prompt": "把牛奶划掉", "kind": "done"}`。带 `"fit_only": true` 的语句参与拟合但不参与测量：程序生成的语句请这样标记。各种类应使用相同的任务和名称，否则起决定作用的是话题而不是请求。

启用该选项后，技能的回答带有 `x_cortiq_route.request`：`{kind, grants, nearest, errors}`。两个种类过于接近时 `kind` 为 null。只有明确的更改，`grants` 才为真。这是一种解读，不是许可：执行写入的程序必须自行检查操作、对象和版本，有疑问时询问用户。

`--admit` 是技能自己的界限：更远的请求按文件中没有该技能来决定。

## 小模型的文件默认值

`sampling.loop_stop = 1`：回答尾部开始重复时停止（结束原因 `loop`），返回文本中该段只出现一次。`sampling.history_turns = 1`：网络只看到最后一轮用户消息，因为小模型会复制自己之前的回答。记录始终保留对话记忆。

## 运行

`cortiq run` 和 `cortiq serve` 默认让 Embryo 文件运行在常驻 GPU 图上（`CMF_GPU=wgpu`、`CMF_EMBRYO_RESIDENT=1`，在 Mac 上是基于 Metal 的 wgpu），除非你指定了后端。`CMF_GPU=0` 走 CPU 路径，贪心输出文本相同。Embryo 文件在 CPU 上使用浮点激活值，因为它的路由器是按精确的 φ 拟合的，而其他 q8 模型所用的 8 位激活值会使 φ 偏移 4e-3（`CMF_SDOT=1` 可开启：预填充快 5 倍，文本不同）。两条路径与精确运算的差距都不超过 3e-5。

在 NVIDIA 显卡上，`CMF_GPU=cuda CMF_EMBRYO_RESIDENT=1` 让常驻图运行在 CUDA 上（FFN 中间层最大 2048，wgpu 最大 1024）。提示词按最多 32 个位置一批处理，延续已缓存的对话时也一样；在环形缓冲未回绕之前，一批中的锚点每个内核只启动一次。分批结果与逐位置处理（`CMF_EMBRYO_CHUNK=0`）逐位相同。

C ABI（`crates/cortiq-ffi`，移动应用基于它构建）用同样的引擎调用路由每轮对话，`cortiq_last_route` 给出回答所用的记录。无论 `cortiq_set_gpu` 如何设置，φ 都在 CPU 上计算：在 Xiaomi 12 Lite 上，逐操作 GPU 路径的首次仲裁耗时 235 秒，而 CPU 每个问题约 100 毫秒。

矩阵在设备上保持文件中的形式，即 f16 或 q8_2f（`gpu_wgpu/embryo_wide.wgsl` 配合 `embryo_wide_f16.wgsl` 或 `embryo_wide_q8.wgsl`）。一个 token 约需 80 次调度，两次调度之间的边界比大多数内核本身更耗时（M4 上 8 µs，RTX 2000 Ada 上 5 µs），而且 GPU 只有在大量短线程下才能满载。因此一个线程最多处理一行中的 128 个值，部分和由下一个归一化阶段相加；q8_2f 矩阵的列缩放在生成输入向量的阶段一次性乘入，权重码按整数解包；锚点按绝对位置旋转查询和键，所以环形缓冲中存放的是旋转后的键，打分就是普通点积；值按块累加，只取权重高于最大权重 e^-16 的键；delta 规则及其归一化在每个头共用一个工作组。输出头只读取对数概率高于 −9.21 的簇（`CMF_EMBRYO_HEAD_GATE`；`-1e30` 读取所有行，被跳过的簇的行返回 −1e30）。`CMF_EMBRYO_WIDE=0` 使用 f32 路径。

`CMF_EMBRYO_RING` 设置 Metal 常驻图存储锚点环的方式，在加载文件时读取：`f32`（默认）、`f16`、`q8`（8 位编码，每行一个缩放）或 `q8k_q4v`（键为 q8，值为 4 位、每 32 个值一个缩放）。Embryo-340M 的一个环（2 个 KV 头 × 2048 个位置 × 128）在 f32 下占 4.2 MB，f16 下 2.1 MB，q8 下 1.08 MB，q8k_q4v 下 0.87 MB，因此一个序列的固定状态为 20.1、11.8、7.7 或 6.8 MB。在 33 000 个 token 的英文文档上，一个 Embryo-340M 检查点的困惑度从 32.971 变为 32.972（f16）、32.984（q8）和 32.985（q8k_q4v）。解码速度不变：M4 上在 2k、16k 和 32k token 时各模式均为 206–229 tok/s（5 次交替运行的中位数），因为每个 token 读取 680 MB 矩阵，而环只有 17 MB。键按图中存储的形式取整，即按其位置旋转之后。CPU 路径把插入的每一行取整为相同的值（其环在内存中仍是 f32），因此 `CMF_GPU=0` 给出的 logits 与设备相差不超过 1e-5。CUDA 和 wgpu 图的环仍为 f32。

## 内置工具

在 `/v1/completions` 请求中设置 `builtin_tools: true` 时，模型调用这三个工具由 `cortiq serve` 自己执行；`cortiq tool <name> --args '{…}' [--input FILE]` 可手动运行一个（`--batch`：stdin 每行一个调用）。

- `calc`：有理数上的精确算术。
- `table`：把上一条命令的输出当作表格，做计数、求和与取值。
- `help`：给出 `command` 时，返回该命令的用法行，以及描述中含有 `find` 中词语的选项（取自其 man 页面，否则取 `--help`）。不给 `command` 时，按任务的需要查找命令：`find` 是用几个词描述的任务，返回帮助最匹配的八个命令。检索中名称及其一行描述权重最高，其次是 DESCRIPTION 的开头，再次是包含选项的整页（BM25F）。在 R-help 集的 95 个任务上，用任务自身的句子，有 63 个任务的命令排进前三（只用 NAME 行时为 34）；权重是在其他命令的 777 个 tldr 示例上选定的（前三命中 60 %）。

检索所用的索引：调用中给出的索引（`--input`：帮助语料，每行一个 JSON 对象 `{"name", "man", "help"}`，或 `man -k` 格式的行）；否则为 `CMF_HELP_INDEX` 指向的文件；否则为本机命令类章节的 man 页面（每个进程读取一次，并行读取；只运行 `man`）。`CMF_BUILTIN_HELP=0` 把 `help` 调用留给客户端，用于服务器与执行命令的机器不是同一台的情况。
