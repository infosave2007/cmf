# CUDA 后端

*语言: [English](CUDA.md) · [Русский](CUDA.ru.md) · **中文***

cortiq 通过 wgpu（Vulkan、DX12、Metal）和自己的 Metal 路径在 GPU 上运行。在 NVIDIA 显卡上还有第三条路：
原生 CUDA 后端。它是实验性的，默认关闭：由构建 feature 打开，由环境变量选择。

```bash
cargo install cortiq-cli --features cuda      # 或在源码目录中：cargo build --release -p cortiq-cli --features cuda
CMF_GPU=cuda cortiq run spark-x2.6-4b-q4tp-turbo.cmf --prompt "..." --greedy --no-think
CMF_GPU=cuda cortiq bench spark-x2.6-4b-q4tp-turbo.cmf --ctx 4000 --tokens 60 --core
cortiq gpu        # 显卡和库是否就位
```

构建不需要 CUDA toolkit：不链接任何库。运行时后端打开驱动的 `libcuda` 和 toolkit 的两个库：`libnvrtc`
（编译内核）与 `libcublas`，版本 12 或 13。缺少其中任何一个时，`CMF_GPU=cuda` 在 CPU 上运行并说明原因
（`cortiq gpu` 或 `RUST_LOG=warn`）。

## 服务器

`cortiq serve` 在这个后端上与在其他后端上一样：OpenAI 兼容的 HTTP API，同一端口上还有网页面板。

```bash
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve spark-x2.6-4b-q4tp-turbo.cmf --port 8080 --host 127.0.0.1
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "spark",
  "messages": [{"role": "user", "content": "Explain how a hash map works."}],
  "max_tokens": 256,
  "temperature": 0,
  "enable_thinking": false,
  "stream": true
}'
```

| 地址 | 作用 |
|---|---|
| `POST /v1/chat/completions` | 一轮对话；`stream: true` 边生成边返回，以 `data: [DONE]` 结束 |
| `POST /v1/responses` | 面向智能体的 OpenAI Responses API：函数、流式输出、由服务器保存的对话（[示例](SERVER.zh.md#智能体responses-api)） |
| `POST /v1/completions` | 续写 `prompt` |
| `GET /v1/models` | 所服务的模型 |
| `GET /healthz` | 服务器运行时返回 200 |
| `GET /health` | 状态：模型、设备、运行时间、正在处理的请求 |
| `GET /` | 网页界面：聊天、请求监控、应用的连接设置（[SERVER.zh.md](SERVER.zh.md)）|
| `GET /v1/cortiq/status` | 引擎状态 |

- 请求里必须有 `model` 字段，名字任意：服务器只服务一个文件。
- `--host` 默认是 `0.0.0.0`，即所有网络接口，而且服务器不检查密钥；`--host 127.0.0.1` 让它只在本机可用。
- `CMF_MAX_SEQ` 是每个请求的上下文上限，默认 32 768。
- 接着上一个请求的新请求只读新增部分：共同开头的 K/V 行留在显卡上（20 个新词元 42 毫秒，87 个来自缓存）。
  超过 turbo 文件的封口之后，新一轮会把对话重新读一遍。
- `CMF_SERVE_SLOTS=N` 同时保留 N 个对话，各自的行都在显卡上：默认每四个 CPU 核一个，最多四个。它们的请求在
  显卡上轮流执行。两个请求同时发出，得到的文本与逐个发出时相同，速度为 38 和 64 tok/s，单个请求为 117。
- 每个请求结束后，服务器像 llama-server 一样打印耗时。A40 上一份 20 283 词元的文档，读入、封口并回答：

```
prompt eval time =    8334.96 ms / 20283 tokens (    0.41 ms per token,  2433.49 tokens per second)
       eval time =     710.31 ms /    63 tokens (   11.27 ms per token,    88.69 tokens per second)
      total time =    9045.26 ms / 20347 tokens
```

`scripts/cuda/pod/serve_turbo_check.sh` 在显卡上检查以上全部内容。

## 它能运行什么

带全局或滑动窗口注意力的稠密堆栈，即 Spark-X2.x 一类：q4tp、q8_2f、f16 或 f32 权重，RMS 归一化，逐层的旋转
位置编码，Spark 的逐头输出门，SiLU 或 GELU 的 FFN。对它们，后端提供与 wgpu 相同的两个图接口：

- **解码**：所有层和输出头都在显卡上，隐藏行常驻，每个词元读回一次；
- **提示**：每块 1024 行通过所有层，K/V 行留在解码读取的镜像里；
- turbo 文件的**远场**：超过文件封口的提示先以精确注意力整段读完，之后封口一次；此后每个词元读取显卡上的
  远场状态，其代价和显卡内存不再随文本增长。在混合分支上（见下文），读提示本身也不超出封口时的内存。
  `CMF_O1=off` 在任何长度都保持精确注意力。

文本模型的 f16 文件（转换器的 `f16` 配置，Llama 一类）按文件中的原样在这条分支上运行：解码直接读取半精度值，
提示的 f16 GEMM 把它们作为操作数（`exact` 在显卡上将其展开为 f32），`cortiq loglik` 的设备评分器也从这条分支
取得 logits。RTX 3060 上的 SmolLM2-360M-Instruct f16，512 词元的提示：12 700–13 400 tok/s，解码
241–243 tok/s；同一台机器的 CPU 路径约为 730 和 40。它的 400 条 ARC/MMLU/HellaSwag 试测请求在 6.7 秒内
评完（主机评分器：145 秒），与主机的对数概率相差不超过 0.034，没有答案改变；`CMF_CUDA_PREC=exact`：15 秒，
相差不超过 4e-5。

Qwen3.5 系列的混合模型（`qwen3_5`：GDN 混合器与带门和 Q/K 归一化的全局注意力，稠密 FFN，一个 MTP
块；Qwen3.8-27B）走后端的第二条分支，草稿及其验证也都在显卡上，见[混合模型](#qwen35-系列混合模型)。
Fast Code 堆栈（`qwen4_exp`）有自己的路径（`gpu_cuda/qwen4.rs`），DeepSeek-V4.1-Flash 也是（`gpu_cuda/hyb/dsv41.rs`，见 [DeepSeek-V4.1-Flash](#显存小于文件的显卡上的-deepseek-v41-flash)）。Nemotron Labs Dory（`dory`，循环的 nGPT）连同 turbo 文件运行在混合分支的内核上，见 [Dory](#dory循环的-ngpt)。Muse Glimmer 1.5 30B（`muse_glimmer`：夹层归一化、输出门、每三个滑动窗口层接一个全局层）也在这里运行，文件旁附 DFlash-2 草稿器。其余的（其他 MoE、夹层归一化、这些之外的
输出门）在改动任何状态之前被拒绝，模型走 CPU 路径；`CMF_CUDA_DEBUG=1` 打印原因。

## 工作方式

Rust 一侧是 [cudarc](https://crates.io/crates/cudarc)：用于上下文、内存、模块加载和内核启动的 driver
API。NVRTC 和 cuBLAS 来自机器上的 CUDA Toolkit，12 或 13 均可，由同一个构建查找（`gpu_cuda/libs.rs`）：先在加载器
路径上，再到 `CUDA_PATH` 或 `CUDA_HOME` 指定的文件夹，最后到 `/usr/local/cuda`。驱动的主版本不得低于 Toolkit。内核用 CUDA C 写在 `crates/cortiq-engine/src/gpu_cuda/`，首次使用时按显卡
架构编译；解码注意力按模型的头几何编译。

**解码**把权重保留在其编码中，每个词元把每个矩阵读一次。一个内核 `mv_multi` 在一次启动中用同一输入行乘
多个矩阵（q、k、v 和头门；gate 和 up）。一个 warp 负责矩阵的一行；输入行每个块在共享内存中摆放一次，RMS
归一化和 q8_2f 的列场一并折入。该行按元素为主、以奇数步长存放，所以一个 warp 的 32 条通道读 32 个不同
的存储体。q4tp 一行的 32 个缩放值放在各通道的寄存器里，组的缩放是一次 warp 内 shuffle。注意力是 K/V
镜像上的三个小内核：分数（一个 warp 一行键，一行为 KV 组的四个查询头只读一次）、各块的指数与值的和、
对块求和并乘头门。

**提示**每块把每个权重展开成稠密的 f16 平面一次，用 cuBLAS 在张量核上相乘：操作数 f16，累加和输出 f32。
注意力是每层两次批量 GEMM（分数和值，四个 KV 组一次调用）夹着因果 softmax，按若干行一段，使分数矩阵保持
在约 384 MB。

**远场**（`nystrom.rs`）为封口后的层保留它精确读取的行（最前几行、选出保持精确的行、最后 1800 行的环），
放在与 K/V 镜像相同布局的缓冲区里，另有每个头在 32 个地标上的远场累加量：每层 18 MB。每个词元在精确注意力
的三次启动之外多两次：它要替换的环行并入远场累加量；该行注意力的远场部分作为又一块部分和输出，与近处各行
的内核留下的部分和共用同一个偏移。封口时提示的 K/V 行和每八行取一行的查询从显卡读回，主机在提示的全部行中
选出 248 个精确行。稠密分支在封口前读完整段提示。

混合分支按 wgpu 路径的方式读长提示，所以显卡内存保持在封口时的水平：

1. 最前面的行精确读取，行数取决于显卡在权重之外还能放下多少（8 192；27B 在 16 GB 显卡上为 4 096）。
2. 封口：主机按索引从这些行建出每组的地标、汇点和窗口，显卡把远处的行累加进每个头的累加量
   （`hy_far_insert_n`，每块 8 192 行）。以前由主机逐行重放；32 000 词元时在 7 个核上需要 7.3 秒。
3. 提示的其余部分在 GEMM 上按 1 024 行一块读取。一块的行放在远场近处各行之后。它们注意力的近处部分是精确
   层的两次批量 GEMM，远处部分按行由地标算出（`hy_far_rows`），softmax 同时取两者（`hy_softmax_hf`）。随后
   这块的行进入窗口，被它们挤出的行并入远场累加量。每块的行送回主机。
4. 在提示最后 512 行之前，远场在全部行上重新建立，精确行在全部行中选出。最后这些行读取新的远场。

`CMF_O1_WHOLE=1` 让任一分支和 wgpu 路径都先读完整段提示，以便逐行对比。

## 精度

解码在任何模式下都是 f32。提示由 `CMF_CUDA_PREC` 选择：

| 取值 | 权重 GEMM | 注意力 GEMM |
|---|---|---|
| `fast`（默认） | f16 操作数，f32 累加 | TF32 |
| `tf32` | TF32 | TF32 |
| `exact` | f32 | f32 |

`fast` 与 wgpu 路径矩阵单元内核同级。FFN 的中间量 `act(gate) · up` 除以 16 后转为 f16，GEMM 再乘回，因此
半精度能容纳到百万量级的数值。

## 数据

NVIDIA A40（46 GB），驱动 595.91，CUDA 12.8 库；容器有 Xeon Gold 6342 的 7.65 个 CPU。
`cortiq bench --core`，在该长度的提示之后生成 60 个词元，三次运行的中位数，两条路径交替进行。Vulkan 为
cortiq 0.8.66 加 `CMF_O1=off`（精确注意力，即 CUDA 路径所算的）。

| 文件 | 提示，词元 | 提示，tok/s（Vulkan） | 提示，tok/s（**CUDA**） | 首词元，秒（Vulkan） | 首词元，秒（**CUDA**） | 生成，tok/s（Vulkan） | 生成，tok/s（**CUDA**） | 显存峰值，GB（Vulkan） | 显存峰值，GB（**CUDA**） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q4tp | 1 000 | 3177 | **6132** | 0.31 | **0.16** | 82.9 | **116.9** | 3.6 | **3.5** |
| q4tp | 4 000 | 3789 | **6096** | 1.06 | **0.66** | 80.2 | **111.5** | 4.5 | **3.9** |
| q4tp | 16 000 | 2949 | **4808** | 5.43 | **3.33** | 54.3 | **92.7** | 5.5 | **4.9** |
| q8_2f | 1 000 | 513 | **5926** | 1.95 | **0.17** | 63.5 | **82.7** | 5.2 | **5.2** |
| q8_2f | 4 000 | 528 | **5927** | 7.58 | **0.67** | 60.1 | **80.0** | 6.1 | **5.6** |
| q8_2f | 16 000 | 507 | **4732** | 31.53 | **3.38** | 45.3 | **69.4** | 7.1 | **6.6** |

使用 `CMF_CUDA_PREC=exact` 时，q4tp 的提示在三个长度上为 1807 / 1788 / 1587 tok/s；解码在任何模式下都是
同一段代码。1 000 词元的提示只有一块，两条路径都在 0.16–0.3 秒内读完，所以它的 tok/s 在各次运行之间
波动比其他长度大（CUDA 4524–6165，Vulkan 3132–3784）。

### 封口之后

4 位 turbo 文件在 16 000 到 64 000 词元：走 Vulkan 的远场（在 8 192 行处封口）、CUDA 上的远场（整段提示，一次
封口）和 CUDA 的精确注意力（`CMF_O1=off`），三者交替进行。三次 60 词元运行的中位数，然后每条路径各跑一次
500 词元，得到长生成的速度和解码时显卡占用的内存。

| 提示，词元 | 路径 | 提示，tok/s | 首词元，秒 | 生成，tok/s | 500 词元的生成，tok/s | 显存峰值，GB | 解码时显存，GB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 000 | Vulkan，远场 | 1001 | 15.99 | 83.6 | 85.2 | 4.6 | 4.2 |
| 16 000 | **CUDA，远场** | **2622** | **6.10** | 95.1 | **103.0** | 4.9 | **3.9** |
| 16 000 | CUDA，精确注意力 | 4828 | 3.31 | 92.6 | 92.1 | 4.9 | 4.9 |
| 32 000 | Vulkan，远场 | 1030 | 31.07 | 83.8 | 87.0 | 4.6 | 4.2 |
| 32 000 | **CUDA，远场** | **2161** | **14.81** | 91.1 | **102.5** | 6.0 | **3.9** |
| 32 000 | CUDA，精确注意力 | 3533 | 9.06 | 74.7 | 74.8 | 6.0 | 6.0 |
| 64 000 | Vulkan，远场 | 1061 | 60.29 | 86.0 | 85.9 | 4.5 | 4.2 |
| 64 000 | **CUDA，远场** | **1511** | **42.35** | 84.9 | **100.7** | 8.2 | **3.9** |
| 64 000 | CUDA，精确注意力 | 2149 | 29.79 | 53.5 | 53.4 | 8.2 | 8.2 |

封口后的第一个词元要把远场状态传到显卡并释放提示的行，所以 60 词元的生成速度低于长生成。8 位文件在 CUDA
上的远场：16 000 词元时 2535 tok/s、首词元 6.31 秒、生成 68.5 tok/s；32 000 词元时 2113 tok/s、
15.15 秒、68.4 tok/s。

32 000 词元时远场的首词元时间（14.8 秒）的构成：提示各块 9.0 秒，查询读回 0.7，K/V 行读回 1.1，写入主机缓存
1.0，选择精确行 0.3，封口 2.7 秒。在 pod 的 7.65 个 CPU 上封口每次处理两层；一次一层则为 4.1 秒
（`CMF_O1_SEAL_PAR`）。

## 一致性

参照是使用浮点激活的主机（`CMF_GPU=0 CMF_SDOT=0`）。四个提示，各解码 96 个词元，所有路径沿同一组 id
前进；与参照的最大 logit 差：

| 文件 | 路径 | top-1 与参照相同 | 首词元 | 其后的词元 |
|---|---|---:|---:|---:|
| q4tp | CUDA，`exact` | 384/384 | 0.0001 | 0.0002 |
| q4tp | **CUDA** | 384/384 | 0.020 | 0.016 |
| q4tp | Vulkan | 384/384 | 0.020 | 0.017 |
| q8_2f | CUDA，`exact` | 384/384 | 0.0001 | 0.0002 |
| q8_2f | **CUDA** | 384/384 | 0.019 | 0.023 |
| q8_2f | Vulkan | 384/384 | 0.014 | 0.015 |

精确注意力下的自由贪心运行，六个 20 到 20 255 词元的提示（最长的一个加 `CMF_O1=off`），各 96 个词元：每个
文件在 CUDA 和 Vulkan 上给出相同的 576 个 id。三轮对话，以及两次共享前缀的服务器请求（其 K/V 行被复用），在两条路径上文本相同。Vulkan 各行是 0.8.67 的：
提示之后的首词元走词元图的输出头，而 cortiq 0.8.66 对 q8_2f 文件用的是混合输出头（首词元相差 0.29）。

远场有三项检验。它的词元内核与 `NystromState::step_group` 在随机状态上对比，144 行、环转过一整圈：数值最大
2.3 时相差 3.5e-5（显卡上的单元测试）。从同一次封口（20 255 词元的提示）出发，显卡上的解码与主机上使用浮点
激活的解码对比，96 个词元：每一步 top-1 相同，logits 相差不超过 0.0002（q4tp）和 0.0004（q8_2f）。与按同样
顺序运行的 wgpu 路径对比，两边的提示都用 f32 读取：96/96、0.025（q4tp），95/96、0.50（q8_2f）。在默认精度下，
两条路径的远场更早分开，同一路径的两种精度也是如此：在这个提示上，wgpu 路径的默认精度与 f32 提示的 logits
平均相差 0.04（q4tp）和 0.65（q8_2f），CUDA 路径相同。封口会放大提示的舍入误差，精确注意力不会。埋在
60 000、120 000 和 240 000 字符维基百科文本中的事实，CUDA 上的远场 8 次全部答对
（`scripts/cuda/pod/chain_cuda_passkey.sh`）。

## Qwen3.5 系列混合模型

由 GDN 混合器和带门、带 Q/K 归一化的全局注意力组成的堆栈（`qwen3_5`，其中包括 Qwen3.8-27B）走自己的分支
`gpu_cuda/hyb.rs` 与 `hyb.cu`，接口仍是同样的两个图接口。流水线的草稿轮次、prompt lookup 和服务器在其上
无需改动即可运行。

```bash
CMF_GPU=cuda cortiq run qwen38-27b-q4tp.cmf --prompt "..." --greedy --no-think
CMF_GPU=cuda cortiq serve qwen38-27b-q4tp.cmf --port 8080 --host 127.0.0.1
```

**解码与验证**使用同一个张量核内核：`mma.sync` m16n8k16，操作数 bf16，求和 f32。
- 加载时显卡重排每个 q4tp 矩阵，使每个线程一次加载 16 行分块中属于自己的八个字节。
- 输入行以两个 bf16 平面进入内核，约 17 位有效数字，由算出这一行的内核写入。
- 至多十六行的代价与一行相近：在 3090 上八行为一行的 1.05 倍，十六行约 1.6 倍。
- 一行的运算与同一次启动中有多少行无关。因此验证窗口给出的正是普通词元的比特，带草稿的文本与不带草稿的
  文本相同。
- gate 与 up 合为一个矩阵，每个分块里各有八行。内核的收尾写出 silu(gate) · up，供 down 投影使用。

**GDN 与注意力**
- 一个 GDN 层是两次启动：卷积、其环形缓冲、L2 归一化和门在一次里，delta 规则在另一次里。
- 在 delta 规则中，一个线程负责 3 MB 状态的一列，因此一个 warp 读取 32 个相邻的数；验证时用于回退的状态
  副本由同一次启动写出。
- 注意力读取 f16 的 K/V 镜像。
- 一个词元或一个验证窗口是一个 CUDA 图，按其位置记录重放。
- 对长矩阵组的单行调用每个块取一个分块（gate/up 801 对 745 GB/s）；运算与此无关。

**草稿**
- 一轮的 MTP 草稿是一个 CUDA 图：每一步在显卡上取出其词元的嵌入行（嵌入的前 65 536 行，已重排），运行
  该块和短名单输出头，并在那里取 argmax。一次上传，一次启动，只取回 id。
- 验证在显卡上按主机的平局规则取每行的 argmax，logits 留在显卡上。
- 每轮带来两个及以上词元时，不先测普通词元就进行推测：在这一分支上一轮约等于 1.25 个普通词元。
- prompt lookup 延续与前文某段重复的草稿。其窗口为 8 行；某个 lookup 轮次的草稿全部被接受后为 16 行。
- 部分接受之后，每个 GDN 状态回到窗口起点并重放被接受的行：所有层共两次启动。

**提示**把重排后的权重展开为 f16 交给 cuBLAS，每块 1024 行。注意力在 f16 的 K/V 上运行，GDN 的衔接部分在
f32 内核中运行。

**加载**每个内核的 PTX 缓存在磁盘上（`~/.cache/cortiq/cuda`，`CMF_CUDA_CACHE`），重排在显卡上完成。27B
文件的计划在 4 秒内建好。

**聊天的下一轮**Qwen3.5 的模板在渲染之前的回答时去掉其思考块，因此下一轮从不延续已缓存的 id；循环状态也
无法回退。取而代之，读取提示时显卡在提示的最后一个 `<|im_start|>`（助手标题）处复制 GDN 状态，27B 文件约
150 MB。以其之前的 id 开头的一轮回到那里，只读取后面的内容。该点之前的注意力行是解码没有写过的提示行，
所以在任何草稿轮次之后这份副本都是精确的。草稿头在该点之前的行也会保留。`CMF_KV_REUSE=0` 让每一轮都从头
读取。

围绕一个 10 KB 文件的三轮对话（`scripts/q27cuda/serve_chat.sh`），每一轮都带着模型自己之前的回答：

| 轮次 | 提示，词元 | 重新读取 | **从快照继续** |
|---:|---:|---:|---:|
| 2 | 4 048 | 4 048 个，4.13 秒 | **338 个，0.50 秒** |
| 3 | 4 119 | 4 119 个，4.29 秒 | **78 个，0.24 秒** |

两种方式下三轮的文本都相同，解码速度也一样（第 2 轮 99 对 97 tok/s）。

### RTX 3090 上的数据

Qwen3.8-27B q4tp，RTX 3090（24 GB），驱动 595.91，CUDA 12.8 库，容器有 6.8 个 CPU。`cortiq run --greedy
--no-think`，512 个词元；Vulkan 一列是同一显卡、同一构建上的 wgpu 路径。八个聊天提示，然后是一个复制任务
（复述 14 KB 文档中的 60 行）和一个编辑任务（在 10 KB 文件中改名）。

| 提示 | Vulkan，草稿 | **CUDA，草稿** |
|---|---:|---:|
| chat0：LRU 缓存模块 | 53.6 | **118.5** |
| chat1：SSD 的 FTL | 53.4 | **104.0** |
| chat2：丹麦语文章 | 40.8 | **72.7** |
| chat3：重构 | 62.9 | **141.5** |
| chat4：火车 | 65.5 | **138.6** |
| chat5：JSON schema | 73.9 | **167.5** |
| chat6：博客文章 | 48.0 | **89.0** |
| chat7：摘要 | 63.3 | **125.9** |
| **聊天平均** | 57.7 | **119.7** |
| copy0 | 74.8 | **201.0** |
| edit0 | 71.6 | **220.1** |

- 不用草稿（`CMF_GRAPH_SPEC=0`）：CUDA 49.1 tok/s，Vulkan 40.8。
- 在检查过的每个提示上（chat0、chat3、copy0、edit0），带草稿的文本与不带草稿的相同。Vulkan 在 chat0 上
  不同，它的验证是 int8。
- 提示：4 000 词元时 983 tok/s（Vulkan 560），16 000 时 929，32 000 时 819。
- chat0 的首词元（含加载）：2.5 秒。
- 通过 `cortiq serve`，四个带思考和不带思考的 greedy 请求：86–173 tok/s，不用草稿为 48.9–49.1，文本相同
  （`scripts/q27cuda/serve_ab.sh`）。
- turbo 文件：埋在 60 000 个字符维基百科文本中的事实，8 次中答对 8 次。首词元在 21–23 秒内给出，经 Vulkan 为
  52–58 秒。

**远场上的草稿。** turbo 文件封口之后，验证窗口的行紧跟在近处的行（汇点、保持精确的行、窗口）之后，所以一行把
窗口里更早的行当作近处的行来读，远场则是窗口之前的样子（`hy_far_prep_b`，与单行内核共用一个函数体）。状态只随
被接受的行移动（`o1_spec_commit`）：每行占用环形缓冲的下一个槽位，环满之后，被替换的那一行先并入远场累加量。
被挤出的行由每个（头，地标）一个 warp 并入，远场部分由每个头 256 个线程计算：封口之后一个词元的内核时间为
21.9 ms（之前 23.6 ms），普通文件在 1 000 词元时为 21.5 ms。`CMF_O1_SPEC=0` 让封口之后不用草稿解码。

RTX 3090 上封口之后，turbo 文件在 `cortiq bench --core` 中解码 118–128 tok/s，在概括 100 000 个字符的真实
回答中为 80.3 tok/s（接受 42% 的草稿，不用草稿 45.2；100 000 字符中的事实 8/8）。草稿头读取提示的最后 512
行，封口之后预热，和 wgpu 路径的远场一样。

### 16 GB 显卡上的 turbo

Qwen3.8-27B Turbo 在 RTX 2000 Ada（16 GB，可用 15.6 GB）上，release 构建，`cortiq bench --core`：在该长度的
提示之后生成 60 个词元（bench 的文本是重复的，所以大多数草稿被接受）。对照为同一显卡和构建上经 Vulkan 的
turbo 文件，以及 CUDA 上的普通文件。内存以 1024 MiB 为 1 GB，取整个运行的峰值。

| 提示，词元 | 首词元，秒（**CUDA**） | 首词元，秒（Vulkan） | 解码，tok/s（**CUDA**） | CUDA 不用草稿 | 解码，tok/s（Vulkan） | 显存峰值，GB（**CUDA** / Vulkan） |
|---:|---:|---:|---:|---:|---:|---:|
| 1 000 | **2.55** | 3.58 | **87.3** | 13.9 | 27.9 | 14.6 / 14.1 |
| 4 000 | **9.71** | 14.88 | **86.9** | 13.6 | 26.7 | 14.9 / 14.3 |
| 16 000 | **43.2** | 70.4 | **94.4** | 13.8 | 25.4 | 15.0 / 14.8 |
| 32 000 | **86.2** | 135.6 | **93.5** | 13.8 | 26.7 | 15.0 / 14.8 |
| 64 000 | **174.6** | 277.9 | **93.8** | 13.8 | 26.5 | 15.0 / 14.8 |

- CUDA 上的普通文件：1 000 和 4 000 词元时首词元 2.56 秒和 9.59 秒，到 16 000 时显存不足。
- 真实回答，最多 400 词元：概括 30 000 个字符的维基百科，首词元 CUDA 21.8 秒、Vulkan 39.4 秒，之后 23.7 和
  17.5 tok/s。概括 100 000 个字符：69.8 秒和 114.3 秒，之后 31.5 和 21.3 tok/s。不用草稿时 CUDA 解码
  13.7–13.8 tok/s，写出相同的文本。Vulkan 在 30 000 字符时写出相同的文本，在 100 000 字符时差一个词。
- 60 000 和 100 000 字符中植入的事实：各 8/8。
- 一个对话：第一轮 40 000 个字符，之后在同一进程里问两个问题：每一轮都重新读整段对话（CUDA 26–28 秒，
  Vulkan 40–49 秒）。
- 1 000 行提示块的 2.2 秒花在哪里（`CMF_CUDA_PROF=1`）：GEMM 1.35 秒（约 40 TFLOPS，显卡的上限），权重展开
  为 f16 0.33 秒，GDN 扫描 0.25 秒，注意力 0.15 秒。32 000 词元的提示在最后几行之前重建远场用 3.5 秒：主机上
  选精确行 0.5 秒，行写入各缓存 0.8 秒，显卡上累加远处的行 1.3 秒。

让 27B 在 CUDA 上不超过 16 GB 的做法：

- 每个重排后的矩阵一次分配，一个计划的全部矩阵再合成一次分配：显卡把每次分配向上取整到 2 MiB，64 层上
  这样损失 0.95 GB。
- 每个 GDN 层的状态一次分配，小常量放在共用的 8 MiB 块里。
- 提示块的权重按 64 MiB 的分段展开为 f16，而不是整块展开：一层的 gate/up 对是 356 MB。
- 解码注意力的工作缓冲按本次调用读取的键数确定，而不是按上下文上限：181 MB → 30 MB。

### 文件旁的 DFlash 2

已发布的 DFlash 2 草稿器（`z-lab/Qwen3.8-27B-DFlash2`）一次前向写出一轮七个词元。它有五层，上下文是主干
第 5、19、33、47、61 层之后的行。在这一分支上，块在显卡上运行：
- 四位矩阵走同一个张量核矩阵向量乘；
- fc、卷积核投影和选择器在 cuBLAS 上以 f16 运行；
- 行卷积、头归一化和对上下文的注意力用各自的内核。

主干的图在途中把抽头行复制出来，草稿器的上下文在显卡上由它们构建。

```bash
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir dflash2
cortiq convert --model dflash2 --output qwen38-27b-q4tp.cmf --dflash-sidecar --quant q4tp   # 写出 qwen38-27b-q4tp.dflash.cmf
CMF_GPU=cuda CMF_DFLASH=1 cortiq run qwen38-27b-q4tp.cmf --prompt "..." --greedy --no-think
```

每一轮交给按这块显卡的价格能带来更多词元的草稿器。一个块约等于 0.19 个普通词元，验证八行为 1.24。
- 边车头部的路由器读取主干在末端的行。它按这些价格在记录下来的轮次上拟合（`cortiq dflash-route-fit …
  --prices`）。
- 没有路由器时，由测得的各草稿器接受率决定。
- 复制留给 MTP 链：尾部重复八个及以上词元，或 lookup 一直命中。来自词表高位部分的文本也一样。

RTX 3090 上的十个提示，release 构建，tok/s：

| 提示 | MTP 链 | **DFlash + 路由器** |
|---|---:|---:|
| chat0 | 121.2 | **125.8** |
| chat1 | 102.1 | **103.4** |
| chat2 | 72.8 | **69.9** |
| chat3 | 141.5 | **152.9** |
| chat4 | 138.8 | **156.5** |
| chat5 | 167.0 | **188.2** |
| chat6 | 93.7 | **97.1** |
| chat7 | 124.7 | **133.0** |
| **聊天平均** | 120.2 | **128.4** |
| copy0 | 198.9 | **183.5** |
| edit0 | 220.3 | **197.6** |

- 文本与不用草稿时相同，四个服务器请求和三轮对话也一样。
- 读完第一个提示后才构建这个块（0.9 秒），所以首词元晚 0.5 秒。
- 复制和编辑慢 8–10 %：块的第一轮只构建一次提示的上下文，显卡上 100 ms，主机上复制抽头行用得更多。
- 没有 MTP 头的主干（[Arete-27B Turbo](https://huggingface.co/infosave/Arete-27B-Turbo-cmf)）每一轮都由块起草：
  chat0 从 49.2 提到 102.1 tok/s，文本相同。Qwen3.8-27B、Arete-27B Turbo 和 OrcaCyber-Nano-1.0 Turbo 的 sidecar
  （路由器按这些代价拟合）放在 Hugging Face 上，与模型文件并列。

## Dory：循环的 nGPT

Nemotron Labs Dory 有一个输入块、一个在同一组权重上多次运行的循环块和一个输出块；子层是注意力或 SwiGLU
MLP，每一行都在单位球面上。它运行在混合分支的内核上（`gpu_cuda/hyb/dory.rs`、`dory.cu`），只支持 q4tp 文件。

```bash
CMF_GPU=cuda cortiq run dory-turbo.cmf --prompt "..." --no-think
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve dory-turbo.cmf --port 8080 --host 127.0.0.1
# 服务器启动后，在另一个终端里
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "dory", "messages": [{"role": "user", "content": "你好"}], "enable_thinking": false, "stream": true}'
```

服务器的端点和设置见 [服务器](#服务器) 和 [docs/DORY.zh.md](DORY.zh.md#服务器)；`"enable_thinking": false` 让 Dory 直接回答。

- **一个词元**：每个矩阵都走分支的张量核矩阵向量乘，每个 tile 八个 warp、每个块一个 tile（Dory 的矩阵宽
  2560 到 7168 列）。gate 和 up 合成一对，它们的缩放写进 q4tp 阶梯里，矩阵向量乘的尾部直接写出 silu(g) · u。
  两次矩阵向量乘之间：带单位头和查询缩放的旋转、对键的一次遍历（flash decoding，每个块用自己的最大值）、
  门控、nGPT 残差（这一行留在寄存器里）。K 和 V 为 f16：滑动层的在窗口加一轮回退的环形缓冲里，全注意力层的
  按位置存放。一个词元的每个阶段都是一个 CUDA 图。
- turbo 文件的**路由器**在第一次循环后决定：显卡跑完输入块和这一次循环，主机给状态（10 KB）打分，然后显卡
  跑输出块，或者先跑第二次循环。
- **提示**用 GEMM 计算，每次 512 行：每个权重每块只展开成 f16 一次，全注意力层的注意力是夹着带掩码 softmax
  的两次批量 GEMM（每次 128 行查询，`CMF_DORY_ATT_ROWS`），滑动层也一样，在从环形缓冲展开的窗口上计算。
  turbo 文件里这些行只跑一次循环。最后 ((n − 1) mod 64) + 1 行在张量核路径上跑全部循环，和 wgpu 路径的最后
  一块一样。
- turbo 文件的**封口**：全注意力层的行回到主机并离开显卡，远场会丢失的行被选出来保持精确（`pick_exact_rows`），
  远场像分支的一样上传。主机按索引从这些行构建每个 KV 头的地标、汇点和窗口（`seal_gathered_rows`），显卡对
  远行求和（`hy_far_insert_n`）。封口之后，一个词元读取它的精确行（汇点、选中的行、窗口）和每个头 32 个地标。
- **长的 turbo 提示**保持在固定的上限之内，和 wgpu 路径及混合分支一样：
  1. 前 8 192 行精确读取（显卡放不下时更少；手动用 `CMF_O1_PREFIX_MAX`），然后封口。这些行在主机上开启一个
     存档（在内存里，或在 `CMF_O1_SPILL` 下的文件里）。
  2. 其余部分以 512 行为一块走 GEMM。全注意力层的行放在远场近行之后：它们注意力的近部分是精确层的批量
     GEMM，远部分逐行来自地标（`hy_far_rows`），一次 softmax 合并两者（`hy_softmax_hf`、`hy_attn_out_f`）。
     然后这一块进入窗口，被挤出的行进入远场和。每块的行都进入存档。
  3. 在提示最后 512 行之前，远场在全部行上重新构建，精确行在全部行中选出。最后的行读取它：最后
     ((n − 1) mod 64) + 1 行跑全部循环，每次最多 16 行，放在近行之后，就像混合分支上的验证窗口。

  在前缀之后 512 行以内结束的提示精确读取，并在末尾封口。

### Dory 在 RTX 3090 上

release 构建，两列用同一张显卡和同一个构建；Vulkan 是 wgpu 路径。

| | CUDA | Vulkan |
|---|---:|---:|
| `dory-turbo`，12 个 200 词元的真实提问，tok/s | **201.4** | 120.9 |
| `dory-q4tp-v2`，同上，tok/s | **159.6** | 86.9 |

`cortiq bench --core`，在该长度的提示之后生成 60 个词元：

| 提示，词元 | 首个词元，秒（CUDA） | 首个词元，秒（Vulkan） | 解码，tok/s（CUDA） | 解码，tok/s（Vulkan） |
|---:|---:|---:|---:|---:|
| `dory-turbo` 1 000 | **0.26** | 1.09 | **231.9** | 110.1 |
| 4 000 | **0.78** | 4.90 | **215.2** | 88.0 |
| 16 000 | **6.11** | 39.05 | **212.7** | 84.1 |
| 32 000 | **13.64** | 78.42 | **216.0** | 85.2 |
| 64 000 | **32.95** | 162.58 | **214.1** | 91.6 |
| `dory-q4tp-v2` 1 000 | **0.36** | 1.66 | **156.9** | 72.1 |
| 4 000 | **1.17** | 7.64 | **146.0** | 58.3 |
| 16 000 | **5.38** | 60.07 | **127.9** | 33.3 |
| 32 000 | **12.82** | 197.27 | **111.3** | 21.4 |

- 12 个提问的贪心文本在第二次运行中与 CUDA 路径自身相同，两个文件上 128 个词元与 wgpu 路径相同；提示的最后
  logits 与 Vulkan 的 KL 在 4e-6 到 7e-4 之间。
- 在 60 000 个字符的维基百科文本中插入事实（密钥、访问码、密码、房间号）：8/8，首个词元 5.7–6.4 秒，封口
  之后解码 163–172 tok/s。
- 封口之后远场的 K/V 占 257 MB（Vulkan 502 MB）。在 0.8.70 和 0.8.71 中，读取长提示时显存峰值会增长：
  `dory-turbo` 在 1 000 词元时 3.7 GB，16 000 时 5.2 GB，64 000 时 7.7 GB（Vulkan 2.9、3.6、3.6）——提示在
  封口之前被整段读取。现在它保持不变，见 [Dory 在 16 GB 显卡上](#dory-在-16-gb-显卡上)。
- 100 000 个字符中的事实：同样 8/8，首个词元 9.9–10.5 秒。wikitext-2 困惑度（12 个 512 词元窗口，`cortiq
  ppl`）：13.689，Vulkan 为 13.683（`dory-turbo`）；13.696 对 13.696（`dory-q4tp-v2`）。

### Dory 在 16 GB 显卡上

`dory-turbo` 在 RTX 2000 Ada（16 GB）上，release 构建：本版本、0.8.71（整段读取提示后再封口）以及同一张显卡上
的 wgpu 路径（Vulkan），轮流运行。`cortiq bench --core`，在该长度的提示之后生成 60 个词元；峰值是整个运行中
显卡的峰值，以 1024 MiB 为 1 GB（`scripts/dory_cuda/ceiling.sh`）。

| 提示，词元 | 首个词元，秒（**CUDA**） | 0.8.71 | Vulkan | 解码，tok/s（**CUDA**） | 0.8.71 | Vulkan | 峰值，GB（**CUDA**） | 0.8.71 | Vulkan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 000 | **0.51** | 0.51 | 1.84 | **84.0** | 84.0 | 63.9 | **3.44** | 3.49 | 2.92 |
| 4 000 | **1.72** | 1.73 | 8.52 | **79.0** | 79.0 | 56.0 | **3.49** | 3.66 | 2.93 |
| 16 000 | **8.84** | 10.80 | 70.5 | **80.7** | 80.3 | 55.9 | **3.80** | 4.99 | 3.52 |
| 32 000 | **17.07** | 25.21 | 149.0 | **80.2** | 80.1 | 56.1 | **3.80** | 5.72 | 3.52 |
| 64 000 | **33.41** | 69.14 | 306.0 | **80.2** | 80.3 | 53.9 | **3.80** | 7.47 | 3.52 |

- 从 16 000 词元起，无论提示多长，显卡都占 3.80 GB：峰值出现在精确前缀的最后一块，这时显卡上有九个全注意力
  层的 8 192 行（288 MiB 的 K/V 和 144 MiB 的查询）以及注意力的分数缓冲。远场上传之前这些行就离开显卡。前缀
  之后，一个 512 行的块在任何位置的代价都相同，所以 64 000 词元时首个词元只用 0.8.71 的一半时间。
- 12 个 200 词元的真实提问：CUDA 75.5 tok/s，Vulkan 58.9，文本 99.1% 与 Vulkan 相同，和 0.8.71 一样（短提示走的
  还是原来的路径）。wikitext-2 困惑度（12 个 512 词元窗口）：13.689（Vulkan 13.683），与之前相同。
- 在 60 000 和 100 000 个字符中插入的事实：各 8/8，首个词元 8.5–9.5 秒和 13.1–13.7 秒（0.8.71 为 9.9–11.4 和
  17.2–18.1 秒）。100 000 个字符（约 25 000 词元）的摘要：首个词元 14.2 秒，0.8.71 为 19.5，Vulkan 为 115.5，
  之后 80 tok/s。
- 前缀之后提示经远场读取，和 wgpu 路径相同，而 0.8.71 每一行都精确读取。所以长回答更接近 Vulkan 的：在这个
  摘要上两者前 221 个字符相同，之后几乎逐字一致；0.8.71 只有前 76 个字符相同，摘要的措辞是它自己的。
- 读取提示期间存档放在主机上，每行 92 KB：64 000 词元时进程内存峰值 8.0 GB，0.8.71 为 21.1 GB。使用
  `CMF_O1_SPILL=DIR` 时这些行放在文件里（5.45 GB，远场重建后删除），进程自身的内存为 1.25 GB（不含映射的模型
  文件）；首个词元和文本相同。
- `cortiq serve` 处理 60 000 个字符（15 277 词元）的文档：8.3–9.4 秒读完，回答 79 tok/s，服务器整个运行期间显卡
  最多 3.77 GB。走 Vulkan：66.4 秒、55 tok/s、4.34 GB，回答的开头相同（`scripts/dory_cuda/serve_check.sh`；还有
  接续的一轮对话、工具调用、流式回答和同时两个槽位）。

## 低于 1 比特的文件：NVG 转换器和训练器

NVG 路径——`convert --quant blr --blr-method nvg`、`nvg-bench`、`nvg-train`——在 `CMF_GPU=cuda` 下全部在显卡上
运行，不需要 Vulkan 适配器：校准前向及其 Gram 矩阵、编码器（白化、潜变量、规范旋转、闭式度量、离散结点）和
训练器（教师 top-k、前向、穿过 GDN 混合器与门控注意力的反向扫描、度量上的 Adam、符号潜变量）。文件、快照和
保存的训练状态与 wgpu 路径相同：一个后端保存的状态可以在另一个后端继续。实现方式以及与 wgpu 路径的一致性见
[BLR_NVG.md §8](BLR_NVG.md#8-on-cuda-cmf_gpucuda)。

```bash
CMF_GPU=cuda cortiq convert --model <hf 目录> --quant blr --bpw 0.55 --blr-method nvg --calib calib.txt --output m.cmf
CMF_GPU=cuda cortiq nvg-train m.cmf --teacher teacher.cmf --calib text.txt --tokens 1048576 --window 512 --batch 8 \
    --lr 1e-3 --topk 64 --train-signs --sign-opt fact-mom --output m-trained.cmf
```

一块 RTX PRO 6000 Blackwell（96 GB）；wgpu 一列是同一块显卡经 Vulkan 的结果：

| | wgpu | CUDA |
|---|---:|---:|
| Qwen3.5-0.8B，1.0 比特/权重：整个转换 | 492 s | 64 s |
| 一层的校准 / 一层的编码 | 2.6 s / 17.3 s | 0.45 s / 1.5–1.7 s |
| 训练一步，8 × 512 词元，度量和符号 | 0.69 s | 0.28 s |
| 100 万词元的训练，整个运行 | 227 s | 97 s |
| Qwen3.8-27B，0.55 比特/权重：教师 top-64 前向 | 2.7k tok/s | 5.0k tok/s |
| 训练一步，8 × 512 词元，度量和符号 | 5.48 s | 2.97 s |
| 100 万词元：256 步及其教师前向 | 29.5 分钟 | 16.2 分钟 |
| 一层的编码（同时处理三个张量） | 103–107 s | 28–30 s |

0.8B 训练后的留出 KL：CUDA 为 1.4440，wgpu 为 1.4490；在 CUDA 上重复转换得到相同的字节。

## Blackwell 显卡上的 Qwen4-35B-A3B

在 compute capability 12.0 的显卡（RTX 50、RTX PRO Blackwell）上，该模型的加速来自三点：以 NVFP4 存储、由 FP4
张量核心相乘的专家；文件旁的 DFlash 2 草稿器；以及把状态留在张量核心上的提示词内核。后两点对 `q4tp` 文件同样有效；
其他设备请使用 `q4tp`。

```bash
cortiq convert --model Qwen/Qwen4-35B-A3B --quant nvfp4 --output qwen4-35b-a3b-nvfp4.cmf
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir dflash2
cortiq convert --model dflash2 --quant q8_2f --output qwen4-35b-a3b-nvfp4.cmf --dflash-sidecar
CMF_GPU=cuda cortiq serve qwen4-35b-a3b-nvfp4.cmf --port 8080 --host 127.0.0.1
```

服务器的端点和设置见[服务器](#服务器)。

- **`--quant nvfp4`** 把路由专家和共享专家存为 NVFP4，其余与 `q4tp` 配置相同。旁边的草稿头文件（`.mtp.cmf`）也必须是
  `nvfp4`。
- **草稿器** `<模型>.dflash.cmf` 位于文件旁时会自动加载，每轮起草一个块。贪心请求按 argmax 接受，采样请求在窗口的每一行
  抽样，因此同样使用草稿。`CMF_DFLASH_PICK=mtp` 保留 MTP 头，`CMF_DFLASH=0` 不使用草稿器。
- **提示词**的专家在 FP4 核心上计算（输入以两项 NVFP4 表示），稀疏注意力按相邻八个查询共同保留的块计算，门控 delta
  规则每步处理 16 个 token，状态保存在张量核心的累加器中。

RTX PRO 6000 Blackwell Server Edition，`cortiq serve`，一次一个请求，贪心，生成 1 024 个 token，tok/s：

| | 0.9.44，`q4tp` | `q4tp` | `nvfp4` |
|---|---:|---:|---:|
| 生成，开启思考：对话 | 302 | 384 | 337 |
| 生成，开启思考：JSON | 414 | 717 | 618 |
| 生成，开启思考：散文 | 265 | 285 | 263 |
| 生成，关闭思考：对话 | 183 | 329 | 331 |
| 生成，关闭思考：JSON | 183 | 592 | 573 |
| 生成，关闭思考：散文 | 183 | 269 | 261 |
| 16 700 token 的提示词 | 9 645 | 17 107 | 17 281 |
| 33 400 token 的提示词 | 8 159 | 16 927 | 17 335 |
| 显存峰值，GB | 25.6 | 25.9 | 27.1 |

0.9.44 由 MTP 头起草，而关闭思考时它在 CUDA 上完全不起草：这是一个缺陷，因此比较内核与草稿器应看开启思考的几行。
使用 MTP 头时，`q4tp` 文件在这几行上现为 340、458 和 301 tok/s；不用草稿时两个文件都是 208，0.9.44 为 187。温度 0.7、top-p 0.95 时，三种文本为 257、389 和
217 tok/s，0.9.44 为 170。不同草稿器下贪心文本可能不同：窗口中各行的舍入与单行不完全一致。

16 384 token 窗口上的困惑度（每种文本 6 个窗口），越低越好：

| | 0.9.44，`q4tp` | `q4tp` | `nvfp4` |
|---|---:|---:|---:|
| wikitext-2 | 6.825 | 6.818 | 6.787 |
| 源代码 | 2.961 | 2.960 | 2.947 |

NVFP4 专家与块并集注意力的思路来自 NInfer（Apache-2.0）和 Basalt（MIT）。此处未测量其他 Blackwell 显卡。

提示词与窗口所用的内核与较早的显卡共用。NVIDIA L4（24 GB），同一个 `q4tp` 文件，MTP 头：

| | 0.9.44 | 现在 |
|---|---:|---:|
| 生成，开启思考：对话 / JSON / 散文，tok/s | 89 / 123 / 80 | 90 / 117 / 76 |
| 生成，关闭思考，tok/s | 56 / 56 / 56 | 88 / 120 / 78 |
| 不用草稿的生成，tok/s | 56 | 57 |
| 16 700 token 的提示词，tok/s | 1 741 | 2 480 |
| 33 400 token 的提示词，tok/s | 1 438 | 2 458 |
| 显存峰值，GB | 23.5 | 23.5 |
| 困惑度，4 个 16 384 token 窗口，文本 / 代码 | 5.787 / 3.233 | 5.793 / 3.231 |

两个版本的一轮草稿都用时 22 ms；开启思考时速度不同，是因为回答内容不同。使用 DFlash 2 草稿器并关闭思考时，L4 上三种文本为 88、152 和 73 tok/s，显存少用 1.5 GB。

### 16 GB 显卡上的 Qwen4-35B-A3B

`nvfp4` 文件的专家占 16.9 GiB。显卡放不下全部专家时，由文件旁的路由画像（`<文件>.profile`）挑出最热的专家放入显卡上的专家池，其余的留在锁页内存中。窗口的未命中专家在其所在层运行前调入。

- **专家池为注意力缓存让出空间。** 它位于一段虚拟内存（CUDA VMM API）中，以 32 MiB 的块映射。若某次前向的缓存放不下，就取用专家池最后的槽位；从位置 0 重新开始的序列会把槽位还回去。`CMF_QWEN_ELASTIC=0` 让专家池保持启动时的大小。
- **生成窗口在 CUDA 图中于张量核心上运行。** 在 compute capability 12 上，完整生成窗口（包含 PLE 嵌入、QSA 注意力、head 投影、DFlash 草稿与批量 settle）均在 CUDA 图中捕获，并结合融合 router/units 内核及 GDN 路径上的 PDL 预取。三类张量核心内核：
  - `CMF_QWEN_MV_TC`：q8_2f 矩阵向量乘，TF32/FP16；
  - `CMF_QWEN_EXP_TC`：NVFP4 专家，BF16/FP16，配合快速 NVFP4 反量化与 FP16 激活；
  - `CMF_QWEN_HC_TC`：hyper-connection 混合，TF32。

  对 compute capability 12 上的 Qwen4-35B-A3B 默认开启。`=0` 关闭某个内核，`=1` 在其他显卡和模型上开启。`CMF_QWEN_EXP_TC_TILES=<gate/up>,<down>` 设置专家内核的行分块（默认 `1,4`）。
- **提示词**在 16 GB 显卡上默认按层优先（layer-major）以每块 2 048 token 预填充，使用精简工作缓冲区、锁页主机专家注册，并在提示词读取与生成阶段与专家传输重叠执行：16 700 token 提示词可达 13 532 tok/s，33 400 token 可达 14 355 tok/s，且不会缩小生成专家池。
- `CMF_CUDA_CARD_MB=<n>` 让引擎按 n MiB 的显卡规划显存。下面的数字就是这样在一张更大的显卡上测得的，其余显存由另一个进程占用。
- `CMF_QWEN_ZERO_COPY=1 CMF_QWEN_ZC_SWAPS=1` 让每个窗口都作为 CUDA 图留在显卡上。未命中的专家经 PCIe 就地读取，窗口之间最热的未命中专家在两条旁路流上换入专家池。专家池稳定后，一个窗口用时 6.0 ms，与全部专家都在显卡上时相同。话题一变，每个就地读取的未命中要 0.2–0.3 ms，因此该模式默认关闭。

RTX PRO 6000 Blackwell Server Edition，`cortiq serve`，一次一个请求，贪心，关闭思考，生成 1 024 个新 token，tok/s：

| | 16 GB，0.9.46 | 16 GB，现在 | 整卡，0.9.46 | 整卡，现在 |
|---|---:|---:|---:|---:|
| 对话 | 259 | 435 | 320 | 480 |
| JSON | 467 | 1 009 | 553 | 1 130 |
| 散文 | 231 | 339 | 253 | 371 |
| 16 700 token 的提示词 | 4 800 | 13 532 | 16 500 | 19 847 |
| 33 400 token 的提示词 | — | 14 355 | — | 19 675 |

16 GB 显卡即同一张卡限制在 16 303 MiB；引擎在其上的峰值为 15.7 GB（`16 070 MiB`，冷专家池首轮生成为 413、996 和 329 tok/s），整卡仅解码为 24.0 GB（32K 上下文为 25.3 GiB）。三个张量核心开关均设为 `=0` 时，基线整卡生成速度为 330、572 和 260 tok/s。经 8 行窗口计算的困惑度（`CMF_QWEN_CUDA_CHUNK=8`，4 个 1 024 token 窗口）：文本 5.452，代码 5.671（不用张量核心内核时为 5.434 与 5.670）。4 096 token 的分块为文本 5.432 与代码 5.671。

### 带图片的 Qwen4-35B-A3B

Qwen4-35B-A3B 通过其视觉编码器读取图片：一个 27 个块、0.45 B 参数的 ViT，单独存放在模型旁边的文件中：

```bash
python3 tools/qwen4_mtp_fetch.py --repo Qwen/Qwen4-35B-A3B --prefix model.visual. --out qwen4-vision
cortiq convert --model qwen4-vision --output qwen4-35b-a3b.vision.cmf --vision-sidecar
CMF_GPU=cuda cortiq run qwen4-35b-a3b-nvfp4.cmf --image photo.jpg --no-think --prompt "图片里有什么？"
```

- **文件**在模型旁边按 `<模型>.vision.cmf`、`<模型>.vis.cmf` 或系列名查找：`qwen4-35b-a3b.vision.cmf` 同时服务于 `qwen4-35b-a3b-nvfp4.cmf` 和 `qwen4-35b-a3b-q4tp.cmf`。`CMF_QWEN_VISION=路径` 指定其他文件，`CMF_QWEN_VISION=` 关闭图片。
- **图片**按 Qwen 处理器的方式缩放：边长为 32 的倍数，像素数不超过 `CMF_QWEN_IMAGE_MAX_PIXELS`（默认 1 048 576，即 1 024 个图片 token；单次运行可用 `--image-max-pixels`）。
- **位置。** 图片 token 采用 interleaved MRoPE（分段 11/11/10）：提示词每个位置的 (t, h, w) 表放在显卡上、与 CUDA 图并存，由注意力和 QSA 索引内核读取。图片之后的文本从其普通序号继续。
- **显存。** 在专家池占满的显卡上，专家池暂时为视觉塔让出空间，并在提示词时收回；显卡仍有余量时，视觉塔留在显卡上供下一张图片使用。
- 图片可在 CUDA 路径和 CPU（`CMF_GPU=0`）上运行；Vulkan 或 Metal 运行会拒绝图片。
- `cortiq serve` 接受 OpenAI 的 `image_url` 部分：`data:` URL、`http(s)://` 链接或本地路径。

视觉塔的输出行在相同 patch 上与 transformers 的 Qwen3-VL 视觉模型（f32）一致（余弦 1.000000，相对误差 1.7e-4），位置与 transformers 的 `get_rope_index` 逐 token 一致。RTX PRO 6000 Blackwell Server Edition，`nvfp4` 文件，贪心解码，关闭思考；16 GB 一列为同一显卡限制到 16 303 MiB：

| | 整卡 | 16 GB |
|---|---:|---:|
| 视觉塔，640×480 图片（300 个图片 token），秒 | 0.07 | 0.14 |
| 视觉塔，1600×1200 图片（1152×864，972 个图片 token），秒 | 0.25 | 0.32 |
| `cortiq serve` 请求，640×480 图片，36 token 回答，秒 | 0.19 | 0.40 |
| `cortiq serve` 请求，1600×1200 图片，49 token 回答，秒 | 0.48 | 0.79 |
| 1600×1200 图片之后生成 512 token，tok/s | 452 | 396 |
| 以文本提出相同问题后生成 512 token，tok/s | 408 | 386 |
| 显卡峰值显存，MiB | — | 16 064 |

进程读取的第一张图片会从文件加载视觉塔（1.7 秒），任何类型的第一个请求都会把模型放到显卡上（此处 3.4 秒）。

## 带循环适配器的 Qwen4-35B-A3B

[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) 是一个适配器，让模型的中间层
（40 层中的第 12–27 层）对每个 token 走两遍或三遍。`cortiq convert --loop-sidecar` 把它写成
`<模型>.loop.cmf`；放在模型文件旁边时随模型一起加载，`--loops N` 设定遍数（1 为原模型，不加参数则用适配器自带的
遍数）。

```bash
cortiq convert --model ckpt_best.safetensors --output qwen4-35b-a3b-q4tp.cmf --loop-sidecar
CMF_GPU=cuda cortiq run qwen4-35b-a3b-q4tp.cmf --loops 2 --prompt "..."
CMF_GPU=cuda cortiq serve qwen4-35b-a3b-q4tp.cmf --loops 2 --port 8080 --host 127.0.0.1
```

服务器的接口与设置见[服务器](#服务器)一节；遍数在启动时确定。

显卡自己走完各遍。第 11 层之后它把状态保存为锚点并执行第 12–27 层；之后的每一遍先应用适配器的入口（把锚点向
上一遍的出口靠拢，并加上 128 秩的修正），并在第 15、19、23、27 层之前应用混合器，均为 f32 内核
（`q4_loop_entry`、`q4_loop_mix`）；第 28–39 层只执行一次。每一遍在显卡上有自己的注意力缓存和 DeltaNet 状态
（`--kv-cache per_loop`，与适配器训练时一致），提示词分块对其各行执行全部遍数，解码步骤与一遍时一样以 CUDA 图
重放。草稿头的回合在循环下照常运行：验证草稿的窗口本身就是带循环的一遍，被拒绝的行会从每一遍的状态中撤回
（`CMF_QWEN_LOOP_MTP=0` 关闭这些回合）。`--kv-cache last_loop` 只保留一套状态，两遍时损失相同，但提示词要逐个
token 读取，且不运行草稿回合。在第 12–27 层内被切分到多张显卡的堆栈在主机路径上运行。

在 NVIDIA L4 上用 `q4tp` 文件，第二遍把模型自身推理文本（156 段，73 939 个 token）的负对数似然降低 5.9 %，
从 0.272 降到 0.256；适配器作者的 PyTorch 代码在 bf16 权重上对同样的文本给出 5.7 %，第三遍没有额外收益。
`cortiq serve`，N 个代码 token 之后的写作任务，256 个 token，贪心，两次运行的平均值：

| 提示词，token 数 | 117 | 1 467 | 5 288 | 17 232 |
|---|---:|---:|---:|---:|
| 2 遍：首个 token，秒 | 0.18 | 1.03 | 3.71 | 13.8 |
| 1 遍：首个 token，秒 | 0.13 | 0.74 | 2.64 | 9.8 |
| 2 遍：生成，tok/s | 84 | 78 | 68 | 63 |
| 1 遍：生成，tok/s | 109 | 103 | 89 | 81 |

两种遍数下显存峰值都是 21.3 GB；没有草稿头时两遍的生成速度为 34–43 tok/s。

不带 CUDA 的构建以同样的方式在 wgpu 显卡（Vulkan、Metal、DX12）上走完各遍：循环层的每一遍一个状态槽，适配器的
钩子为 WGSL 内核，草稿头的回合在循环下运行，提示词按帧读取；在放不下全部专家的显卡上则逐层流式读取
（`CMF_QWEN_STREAM=0` 改为每帧八行）。那里各遍需要 `per_loop` 缓存；`last_loop` 在主机路径上运行。同一块 L4
经 Vulkan、`q4tp`：两遍的生成速度为 43–53 tok/s，一遍为 52–74；读完 5 288 个 token 的提示词分别用 12.0 秒和
8.4 秒；上述文本的前 16 段在两遍时负对数似然降低 11.1 %（CUDA 为 11.5 %）。

`cortiq loglik` 和困惑度路径在显卡上按提示词分块为该家族的堆栈打分：一个内核从输出头的 logits 中取出每一行
目标的对数概率和 argmax（`q4_score`），logits 不离开显卡。上述 156 段文本（110 872 个 token）在 L4 上一遍用
112 秒，两遍用 136 秒；逐步计算时为每秒 50 个 token（`CMF_NLL_SERIAL=1`）。

## 显存小于文件的显卡上的 DeepSeek-V4.1-Flash

DeepSeek-V4.1-Flash（`deepseek_v41`：40 层，384 个路由专家和 1 个共享专家，每个 token 用 6 个；带压缩器和索引器的
稀疏注意力；四路超连接；第 1 层和第 14 层的 Engram n-gram 表；三级 DSpark 草稿器）从第一层到输出头都在显卡上运行。
显卡保存注意力、路由器、共享专家和缓存。路由专家分为三部分：超出单次调用所需的显卡槽位长期固定专家；
主机锁页内存组成的 RAM 层保存其余专家（加载时打包一次，未命中只需一次 DMA 拷贝）；两处都没有的从文件读取。
固定的专家和 RAM 层的专家按文件旁的路由画像（`<文件>.profile`，即 Qwen4 的 `CMF_QWEN_PROFILE` 读取的格式；
`CMF_DSV41_PROFILE` 可指定其他文件）从最热的开始选；没有画像时每层平均分配。`CMF_DSV41_PIN=0` 让所有槽位作为
最近所选专家的缓存。在 `CMF_GPU=wgpu`（Vulkan）下，同一套网络作为一条设备流水线运行。

```bash
CMF_GPU=cuda cortiq serve dsv41-1214-code-q2tp.cmf --port 18080 --host 127.0.0.1
```

构建日志会写明各部分放在哪里：

```
deepseek_v41 on CUDA: the drafter left out, its 7.7 GB hold experts instead (CMF_DSV41_SPEC=N or auto loads it)
deepseek_v41 on CUDA: 99.7 GB of experts through 7296 card slots of 13.0 MB (95.2 GB), 6896 of them pinned (hottest first by the routing profile); host memory tier of 813 experts
deepseek_v41 on CUDA: 40 layers of 192 experts, 98.8 GB on the card, 0.13 GB of caches for 32768 positions, prompt calls of 512 rows, built in 10.9 s
```

- **Engram 行**每个 token 48 行，在主机上从映射的文件读取，随调用一起送出。表可以保存 DeepSeek 发布的 E4M3 字节，
  也可以保存 E2M1 半字节，比例仍为原 E8M0 比例乘以 64：字节数减半（两张表 104 GB 而不是 203 GB），每行与源的
  余弦相似度为 0.994。
- **草稿**：在能放下全部专家的显卡上，文件中的 DSpark 各级（7.7 GB）提出草稿 token，由 token 的调用验证。
  流式加载专家的显卡只有在 `CMF_DSV41_SPEC` 要求时才加载草稿器：一轮的多行比单个 token 选中更多专家，未命中
  比 token 增长得更快（下文 RTX PRO 6000 上不用草稿 60.7 tok/s，用草稿 20.5 tok/s）。`CMF_DSV41_SPEC=N` 固定每次调用
  N 个草稿，`auto` 按轮次计时选择（192 专家裁剪上 52.8 tok/s，不用草稿 63.7），`0` 不加载草稿器。
- **速度取决于专家放在哪里。**每个 token 选 240 个专家（40 层每层 6 个）。显卡上的专家不额外花时间；RAM 层中的
  专家需要一次总线拷贝；两处都没有的专家要读文件。普通文本上路由的选择很分散，速度取决于显卡和 RAM 合起来
  容纳多大比例的专家，而不只是显卡。`cortiq bench` 使用合成提示词，选择更集中：它的生成速度是上限，不是对话的速度。

测量条件：贪心解码，256 个 token 的代码回答（`cortiq run`），未注明者为 CUDA：

| 文件 | 显卡，主机内存 | 生成 | 启动 |
|---|---|---:|---:|
| code-q2tp，每层 192 个专家 | RTX PRO 6000 96 GB，176 GB | 63.7–65.6 tok/s | 10 秒 |
| 同上，服务器跑十个短任务 | | 15–51 tok/s | |
| 同上，按轮次计时选择草稿（`CMF_DSV41_SPEC=auto`） | | 52.8 tok/s | 12 秒 |
| code-q4tp，每层 128 个专家 | RTX PRO 6000 96 GB，176 GB | 60.7 tok/s | 9 秒 |
| 同上，`CMF_DSV41_PIN=0` | | 11.5 tok/s | 1204 秒 |
| 同上，加载草稿器 | | 20.5 tok/s | 11 秒 |
| 同上，Vulkan | | 38.2 tok/s | 8 秒 |
| code-q4tp | A100 40 GB，83 GB | 1.3 tok/s（`PIN=0` 时 0.6） | 255 秒 |
| q2tp-v2，每层 128 个专家，带画像 | A100 40 GB，83 GB | 8.8 tok/s（无画像 6.7） | 131 秒 |

在 RTX PRO 6000 上每个专家都在显卡或 RAM 层中，画像不起作用（63.7 对比无画像 65.6 tok/s）；在 A100 上它让 57%
的路由落在显卡上，而不是 31%。短请求一开始用到的是上一个请求没用过的专家，所以服务器在不同任务上的速度低于单个长
回答。困惑度（8 个 512 窗口）：192 专家 q2tp-v2、128 专家 q4tp、128 专家 q2tp-v2 三种裁剪的 wiki.test.raw 分别为
12.96 / 22.95 / 29.36，代码为 4.25 / 5.06 / 5.16；192 专家的裁剪保留代码上 87% 的路由权重，128 专家的保留 74%。

## 多张显卡

一张显卡放不下的层栈，会按层切分到交给进程的几张显卡上。每张卡保存自己那些层的权重、K/V 行和循环状态；
token 的状态从一张卡传到下一张卡。

```bash
CMF_GPU=cuda CMF_CUDA_DEVICES=all cortiq serve edge0-145b.cmf            # 110 GB 的文件放在四张 32 GB 的卡上
CMF_GPU=cuda CMF_CUDA_DEVICES=0,1,3 cortiq run model.cmf --prompt "..."   # 只用这几张卡，按这个顺序
CMF_GPU=cuda cortiq run model.cmf --gpus 2 --prompt "..."                  # 不论大小都切到两张卡上
```

- `CMF_CUDA_DEVICES` 按序号列出显卡，`all` 表示驱动能看到的全部显卡；不设置时后端只用一张卡。
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` 让序号与 `nvidia-smi` 一致。
- Fast Code 栈（Qwen3.8-Flash-Next、Edge0）铺满列出的所有显卡。其他栈按权重所需取用列表中的显卡
  （文件字节数乘以 1.2，对比单卡显存减去 3 GiB）；`CMF_CUDA_SPREAD=all|N` 或 `--gpus N` 直接指定张数。
- 切分按层数均分；`CMF_CUDA_SPLIT=12,24,36` 指定第二、第三、第四张卡的起始层。
- Fast Code 栈用卡间拷贝传递状态（有 NVLink 就走 NVLink，否则走 PCIe 点对点），并以流水线方式读取提示：
  提示分成若干段，每张卡各处理一段，主机同时准备下一段的行。其他栈经由主机传递 token 的行。
- compute capability 为 7.0 和 7.5 的显卡（Tesla V100、T4、RTX 20）可运行稠密分支和 Fast Code 栈；
  混合分支需要 8.0 及以上，在这些卡上设置 `CMF_GPU=cuda` 时混合文件由主机计算。
- `CMF_QWEN_HOST_FALLBACK=0`：显卡拒绝 Fast Code 栈时进程直接停止，而不是改在主机上运行；
  适用于只打算在显卡上运行的文件。

### 四张 Tesla V100 上的 Edge0-145B

4 张 Tesla V100-SXM2 32 GB（compute capability 7.0，交换芯片后的 PCIe 3.0 x8，卡间 NVLink），Xeon
E5-2690 v4，184 GB，驱动 580.178，CUDA 12.4 库。文件 110 GB：48 层，每张卡 12 层，全部 24 576 个专家都在
显卡上（表中最长提示时每张卡 19.1-22.3 GiB），51.8 GB 的 n-gram 表锁定在主机内存中。`cortiq serve`，贪心解码，不思考，
每个请求使用新的代码上下文：

| 提示，token | 提示，tok/s | 解码，tok/s |
|---:|---:|---:|
| 1 737 | 1247 | 78 |
| 6 282 | 2026 | 76 |
| 24 047 | 2613 | 71 |
| 51 198 | 2950 | 65 |
| 102 163 | 2833 | 62 |

提示 2 151 token、回答 5 067 token 的编程任务以 80 tok/s 解码。草稿头在这里每轮起草三个 token；草稿成立
较少时（例如长上下文之后的散文），每轮起草更少（`CMF_QWEN_DRAFT_KEEP`）。

在 compute capability 7.0（V100）上，后端为若干 Fast Code 内核构建专用版本，用事件把各张卡串成流水线，并在
显卡上运行草稿链；其他显卡使用通用内核，草稿链在主机上运行，Qwen4-35B-A3B 除外：在 Ampere 及更新的显卡上，只要专家留出放嵌入表的空间，它的草稿链就在显卡上运行。

8 位（`q8_2f`）的 Qwen4-35B-A3B 文件把专家以其自身的 8 位形式整体放在显卡上：30.1 GiB，条件是显卡有这些空间，
并另有 8 GiB 留给其余部分（没有这些空间的显卡仍走 CPU 路径，cortiq 0.9.32 在任何显卡上都是如此）。在 RTX PRO
6000（96 GB）上，`cortiq run` 的解码速度为 127–131 词元/秒，CPU 路径为 8.5；文件旁有草稿头时为 208 词元/秒。
第一次请求从磁盘读取专家。

### 四张 Tesla V100 上的 DeepSeek-V4.1-Flash

同一台服务器（4x V100-SXM2 32 GB，卡间 NVLink，PCIe 3.0 x8，14 核 Xeon E5-2690 v4，无 AVX-512，184 GB DDR4-2400）
运行 DeepSeek-V4.1-Flash-1214 的完整 400.5 GB `q4tp` 文件。它的 290 GB 专家放不进显卡的 128 GB，因此分布在四处：

- 第一张卡运行整个模型栈。其槽位按路由画像固定最热的专家（`CMF_DSV41_CALL_SLOTS=256` 时固定 `919` 个），
  其余槽位按层缓存每次提示中被选最多的专家；
- 另外三张卡长期存放其次最热的专家（卡 1–3 共固定 `5 449` 个，可按 `CMF_DSV41_DEAL` 按比例分配，GPU 共持有
  `6 368` 个专家，覆盖路由画像的 81.58%）：解码行的输入经 NVLink 传过去，结果行写回第一张卡的缓冲区；
- 没有任何卡持有的选择由主机核心计算（`CMF_DSV41_HOST=1`，严格按 `CMF_DSV41_HOST_EXACT=1` 走 float `q4tp`），
  数据来自锁页主机内存的 RAM 层（`CMF_DSV41_RAM_GB=128` 与 `CMF_DSV41_RAM_RAW=1` 以原始字节存放 `6 948` 个 RAM 专家，
  GPU+RAM 共持有 `13 316` 个专家，覆盖 99.23% 路由权重），否则从文件读取；
- 提示调用中没有任何卡持有、且行数不超过 `CMF_DSV41_HOST_ROWS`（64）的专家，由主机批量内核计算；专家卡的专家在该卡上计算。

在计算能力 7.0 上，DeepSeek-V4.1 内核以软件实现 bf16 路径，解码行通过 `CMF_HYB_VDOT` / `CMF_HYB_VRAW` 绕过模拟张量核
`mma`，主机输入拷贝与计算在传输流上重叠，精确 FP32 AVX2/FMA3 主机内核（`CMF_DSV41_HOST_AVX2`、`CMF_DSV41_HOST_FMA`）
在 14 核 Xeon 上跑满 36.0 GB/s DDR4-2400 带宽（每批调度 0.512 ms，对比标量 1.405 ms；7/7 数值一致性测试通过）。

```bash
CMF_GPU=cuda CMF_CUDA_DEVICES=0,1,2,3 CMF_DSV41_HOST=1 CMF_DSV41_RAM_RAW=1 CMF_DSV41_RAM_GB=128 \
  CMF_DSV41_CALL_SLOTS=256 CMF_DSV41_DEAL=0.4 CMF_DSV41_UNIQUE=1 CMF_DSV41_HOT=2 \
  CMF_DSV41_TAIL_WARM_GB=14 CMF_DSV41_SPEC=auto cortiq serve dsv41-1214-q4tp.cmf --port 18080 --host 127.0.0.1
```

完整 400.5 GB `dsv41-1214-q4tp.cmf` 实测（贪心解码 256 token，严格 float `q4tp`，`HOST_EXACT=1`，`SDOT=0`）：

| 配置 | 解码速度 | GPU / RAM 专家数 |
|---|---:|---|
| 基线（`4x V100` 多卡 + 主机层） | 4.2 tok/s | 5 840 / 4 000 |
| `+ HOST_AVX2 + UNIQUE=1` | 8.2 tok/s | 5 840 / 4 000 |
| `+ RAM_RAW=1 + RAM_GB=105 + CALL_SLOTS=256 + DEAL=0.4` | 11.0 tok/s | 6 368 / 5 699 |
| `+ HOST_FMA + RAM_GB=128 + CALL_SLOTS=256 + DEAL=0.4 + UNIQUE=1 + HOT=2` | 12.7 tok/s（热尾 13.6） | 6 368 / 6 948 |
| `+ DSpark CMF_DSV41_SPEC=auto` | 13.8 tok/s | 5 936 / 6 948 |
| `+ 按文件顺序加载 + 尾部页缓存预热` | 16.4 tok/s | 5 936 / 6 948 |
| `+ 释放已加载页缓存 + CMF_DSV41_TAIL_WARM_GB=14 (DISK_PREFAULT=0)` | 19.2 tok/s（TTFT 298.3 s） | 5 936 / 6 900 |
| `+ CMF_DSV41_TAIL_WARM_GB=14 + CMF_DSV41_DISK_PREFAULT=1` | 19.5 tok/s（热段 21.6–23.3） | 5 936 / 6 948 |

### Muse Glimmer 的图片输入

Muse Glimmer 1.5 30B 的视觉编码器（50 个块）放在一个文件里，所有量化版本共用：`muse-glimmer-1.5-30b.vision.cmf`
（3.9 GB，f16），放在模型旁边即可自动找到（`CMF_MUSE_VISION` 指定其他路径，`0` 表示不使用）。转换需要原始发布中的
`config.json`、`processor_config.json`、索引以及包含 `model.vision_*` 的分片。

```bash
cortiq convert --model Muse-Glimmer-1.5-30B --vision-sidecar --output muse-glimmer-1.5-30b.vision.cmf
CMF_GPU=cuda cortiq run muse-glimmer-1.5-30b-q2tp.cmf --image photo.jpg --prompt "图片里有什么？"
CMF_GPU=cuda cortiq serve muse-glimmer-1.5-30b-q2tp.cmf --port 8080
```

- 图片按原始处理器的方式缩放（Lanczos，边长为 28 像素的整数倍），最多 4 096 个词元；`CMF_MUSE_IMAGE_MAX_PIXELS` 或
  `--image-max-pixels` 可降低上限。图片数量不限，可出现在任意一轮；`cortiq serve` 接受 OpenAI 的 `image_url` 部分：
  `data:` URL、`http(s)://` 链接或本地路径。
- 编码器在 CUDA 和 Vulkan 上运行：显卡有 NVIDIA 矩阵单元时使用矩阵单元，否则使用普通算术。`CMF_MUSE_VISION_GPU=0` 让它留在处理器上。
- 如果模型、草稿器和编码器一起放下后显卡仍有 2 GB 空闲，编码器就留在显卡上；否则每张图片都让各块依次经过两个 74 MB 的槽位
  （`CMF_MUSE_VISION_KEEP=0|1` 手动决定）。最近图片的结果保存在内存中，因此聊天中每张图片只编码一次。
- 在 NVIDIA L4 上，编码器留在显卡上时，187 个词元的图片用时 0.06 秒，726 个词元 0.31 秒，4 028 个词元 2.3 秒；经过槽位时分别为 0.42、0.46 和 2.5 秒。

### 四张 Tesla V100 上的 NemoChonk

NemoChonk（`mistral_large5`：Flash 422B-A24B 和 Nano 95B-A7B）可在处理器、CUDA 和 Vulkan 上运行。专家分布在
`CMF_CUDA_DEVICES` 指定的显卡上；放不下的专家经由最近选用的缓存，未命中的由主机的核心计算。图片和草稿在模型旁边的两个文件里，
`.vision.cmf` 和 `.mtp.cmf`，按文件名自动找到。

```bash
export CMF_NC_HF_REPO=mistralai/NemoChonk-Flash-422B-A24B-Preview   # 磁盘上没有的分片按字节范围读取
cortiq convert --model NemoChonk-Flash --quant q4tp --output nemochonk-q4tp.cmf
cortiq convert --model NemoChonk-Flash --mtp-sidecar --output nemochonk-q4tp.mtp.cmf
cortiq convert --model NemoChonk-Flash --vision-sidecar --output nemochonk-q4tp.vision.cmf
CMF_GPU=cuda CMF_CUDA_DEVICES=0,1,2,3 cortiq serve nemochonk-q4tp.cmf --port 18080 --host 127.0.0.1
```

同一台服务器上完整的 Flash `q4tp` 文件的生成速度，200 个词元（带图片时 80 个），单位 tok/s：

| 请求 | 无草稿 | 有草稿（MTP 和提示词查找） |
|---|---:|---:|
| 散文，已预热 | 12.3 | 15.3 |
| 散文 | 8.8 | 11.4 |
| 代码修改 | 9.4 | 12.3 |
| 图片 | 4.6 | 8.9 |

启用 TinyLFU/2-hit 专家缓存准入（`CMF_NC_CACHE_POLICY=tinylfu`，默认）与 Volta `m8n8k4` FP16 Tensor Core 内核（`CMF_NC_WMMA=1`，默认，带每组动态 FP16 `amax` 缩放）后，在同一台 4× V100 服务器上 160 词元 A/B 实测（CPU Tier-3 溢出时自动 `K=1`）：Rust 代码 `5.8 → 12.9`（TinyLFU）`→ 14.2 tok/s`（TinyLFU + WMMA，`avg_ver` `127.1 → 117.4 ms`），散文 `8.6 → 11.6 tok/s`，`bench --ctx 128 --tokens 128 --core` `52.7 tok/s`（`110/110 = 100%`）。

后续 4× V100 审计 A/B（128 贪心词元，`CMF_MAX_SEQ=65536`，`CMF_NC_CACHE_POLICY=tinylfu`，所有配置输出 `sha256` 逐字节一致）：

- 精确 AVX2+FMA CPU 解码 + 零样本前瞻预取（冷缓存，`K=1`，`M=16, min_layer=16`）：`CPU_EXACT=0, PREFETCH=0` `7.3 tok/s` → `CPU_EXACT=0, PREFETCH=1` `8.0 tok/s` → `CPU_EXACT=1, PREFETCH=0` `11.6 tok/s` → `CPU_EXACT=1, PREFETCH=1` `12.4 tok/s`（+69.9%，全部 `sha256=30b26ab6d6996a65`）。
- 热 page cache 一致性与路由画像预热（`CMF_NC_PROFILE` / `CMF_NC_PROFILE_SAVE`，`CMF_NC_DYNAMIC_SLOTS`，Rust LRU 提示，全部 `sha256=03d4b1f335fb1bf5`）：冷启动 `WMMA=1` `13.8 tok/s`，冷启动 `WMMA=0` `13.8 tok/s`，画像预热（均匀槽位）`25.7 tok/s`，画像预热 + `DYNAMIC_SLOTS=1`（`K=1`）**`28.3 tok/s`**（`K=2`：`23.8 tok/s`；`SPEC=0`：`26.6 tok/s`）。
- CUDA 侧新增 `cuda_q4tp_cache_wmma_prefetch_spec_parity` 测试（`Q4TiledP` 夹具覆盖 `ExpCache`、TinyLFU、异步晋升、前瞻预取、Volta WMMA、`spec_verify` 与回滚）。

此后在同一台服务器上：四个固定提示（俄文与英文散文、代码、JSON），各 200 个贪心词元，启用草稿，第三轮（所用专家已在内存中）：

| | tok/s |
|---|---:|
| 0.9.54 | 16.8 |
| + 主机上的专家由所有线程分担，AVX2+FMA 内核 | 20.0 |
| + 不做前瞻预取（`CMF_NC_PREFETCH=0`，现为默认） | 24.8 |
| + 专家缓存遗忘更慢（`CMF_NC_CACHE_AGE=160`，现为默认） | 27.7 |
| + 已保存的路由画像 | 30.2 |
| + 主机每次计算专家的两行 | 33.6 |
| + 按各层用量分配缓存槽位，每次四行 | 37.5 |
| + 先选出该层专家，再做注意力投影 | 39.2 |
| + 8 位矩阵使用 Volta 张量核心，专家的张量核心内核重写；共享专家放在第一张以外的显卡上 | **48.2** |

两个 Volta 内核都以成对的 FP16 平面接收最多四行输入，每个数 22 位，因此只有 FP32 求和会舍入。一层中 40 MB 的矩阵处理两行从 116 微秒降到 62 微秒，
五个专家从 265 微秒降到 132 微秒，专家相对 FP32 求和的舍入误差从 5e-5 降到 1e-6。`CMF_NC_WMMA=0` 关闭这些内核。

画像从未见过的四个提示在第三轮为 38.1 tok/s。启动后的第一轮要从磁盘读取专家：13–15 tok/s。画像值得在两次启动之间保留：让 `CMF_NC_PROFILE` 与
`CMF_NC_PROFILE_SAVE` 指向同一个文件。

- **一次一个对话。** 显卡只保留一个对话的缓存，因此无论 `CMF_SERVE_SLOTS` 或 `--gpus` 要求多少，`serve` 对该模型只用一个槽位；
  其他请求排队等待。
- **窗口为 16 384 个位置。** 显卡的缓存和服务器的窗口都是这个长度；`CMF_NC_CTX` 或 `CMF_MAX_SEQ` 同时改变两者，窗口越长，留给专家的
  空间越少。显卡上的回答到此结束，返回 `finish_reason: "length"`。更长的提示词由处理器读取，速度很慢。

### NemoChonk 在一张 96 GB 显卡上：CUDA 与 Vulkan

紧凑版 Flash `q4tp` 文件（194.6 GB），RTX PRO 6000（96 GB）配 EPYC 9B45（48 线程，176 GB 内存）。稠密部分、Mistral 的草稿层以及
18 432 个专家中的约 7 700 个在显卡上；其余的留在内存中，由处理器与显卡同时计算。贪心解码，每个回答 200 个词元，专家已读入内存之后，单位 tok/s：

| | 不用草稿层 | 使用草稿层 | 使用草稿层，首次提出的新问题 |
|---|---:|---:|---:|
| CUDA | 46.8 | **80.6** | 63.6 |
| Vulkan（`CMF_GPU=wgpu`） | 39.8 | **62.9** | 54.1 |

- 草稿层文件（`<model>.mtp.cmf`，6.2 GB）放在模型旁边即可自动找到。
- 无论有无草稿，贪心回答在不同运行之间都可能不同，长提示词之后尤其如此：专家会在显卡与内存之间移动，而显卡和处理器的舍入方式不同。
  在 CUDA 上，处理器还会用 8 位激活计算提示词块中的专家。在 Vulkan 上设置
  `CMF_NC_PROMO_Q=0 CMF_NC_PROMO_PREFILL_Q=0 CMF_NC_SPEC=0`（专家不移动，也不用草稿）后回答可以重复，速度约 42 tok/s。
- 草稿数不是固定的：只要该层自身的把握值得一个草稿和一行校验的开销就继续，两项开销都在回答过程中测得。
- 需要路由画像（`CMF_NC_PROFILE`，见上文）：有了它，不在显卡上的专家会在后台一次读入内存。读完之前，最初的回答要等待磁盘。

## 选项

| 变量 | 含义 |
|---|---|
| `CMF_GPU=cuda` | 选择该后端（需以 `--features cuda` 构建） |
| `CMF_CUDA_DEVICE=N` | 显卡序号，默认 0 |
| `CMF_CUDA_DEVICES=0,1,..\|all` | 层栈可以铺开的显卡，第一张为主卡 |
| `CMF_CUDA_SPREAD=all\|N` | 模型取用其中几张，而不是按权重大小决定 |
| `CMF_CUDA_SPLIT=a,b,..` | 第二、第三……张卡的起始层，而不是均分 |
| `CMF_QWEN_PIPE=0` | 显卡依次读取 Fast Code 提示，不走流水线（`CMF_QWEN_PIPE_ROWS=N`：每段的 token 数） |
| `CMF_QWEN_QSA_SPARSE=N` | 上下文达到 N 个 token 后，Fast Code 注意力只对查询可见的键打分；0：对掩码下的全部键打分。V100 上默认 8 192，其他显卡上默认 0（尚未实测） |
| `CMF_QWEN_DRAFT_KEEP=P` | Fast Code 的一轮只起草成立概率不低于该值的位置；0：始终用草稿头的深度。V100 上默认 0.4；其他显卡上 Qwen4-35B-A3B 默认 0.3（在 L4 上实测），其余默认 0（尚未实测） |
| `CMF_QWEN_MTP_DEVICE_DRAFT=0\|1` | MTP 草稿头的草稿链在主机上（0）或显卡上（1：V100，或专家留出空间的 Ampere 及更新显卡），后者时嵌入表（q8_2f）也放在显卡上。默认：V100 和 Qwen4-35B-A3B（在 L4 上实测）在显卡上，其余在主机上 |
| `CMF_LOGLIK_KEEP=0` | `cortiq loglik` 的显卡打分（CUDA 和 wgpu，全注意力模型）在每个请求之后释放 K/V 行；默认情况下，同一上下文的下一个答案选项只在前一个选项留在显卡上的行之上运行自己的 token（分数与重新运行逐位一致，在 ARC/MMLU 上快 2.1–2.3 倍） |
| `CMF_QWEN_LAT_MV2_I8=1`、`CMF_QWEN_MV_INT8=1` | 小矩阵向量乘的 int8 版本（前者用于 V100，后者任何显卡），默认关闭：在 V100 上各使解码最多快 3 %，logits 偏离 f32 参考更远 |
| `CMF_QWEN_HC_Q8`、`CMF_QWEN_Q2_DP4A`、`CMF_QWEN_CUDA_GRAPH`（`=0\|1`） | 超连接以 q8_2f 存放；q2tp 的 gate/up 内核以 int8 输入和 `__dp4a` 运行；一步的启动以 CUDA 图重放。Qwen4-35B-A3B 默认开启（在 L4 上实测），该系列其余模型默认关闭 |
| `CMF_QWEN_MV_TC`、`CMF_QWEN_EXP_TC`、`CMF_QWEN_HC_TC`（`=0\|1`）、`CMF_QWEN_EXP_TC_TILES` | 生成窗口的 q8_2f 矩阵向量乘（TF32/FP16）、NVFP4 专家（BF16/FP16）与 hyper-connection 混合（TF32）在张量核心上运行；对 Blackwell 上的 Qwen4-35B-A3B 默认开启。见 [16 GB 显卡上的 Qwen4-35B-A3B](#16-gb-显卡上的-qwen4-35b-a3b) |
| `CMF_QWEN_VISION=路径`、`CMF_QWEN_IMAGE_MAX_PIXELS=N`、`CMF_QWEN_VISION_KEEP=0\|1` | Qwen4-35B-A3B 图片：另一个视觉文件（为空则关闭图片）、缩放后图片的最大像素数（默认 1 048 576）、图片之后视觉塔是否留在显卡上（默认：专家池未让出空间且另有 4 GiB 空闲时保留）。[带图片的 Qwen4-35B-A3B](#带图片的-qwen4-35b-a3b) |
| `CMF_QWEN_ELASTIC=0`、`CMF_CUDA_CARD_MB=<n>`、`CMF_QWEN_ZC_SWAPS=1` | 专家池保持大小不变；按 n MiB 的显卡规划显存；带窗口间换入的零拷贝 |
| `CMF_QWEN_HOLD_ALL=0` | 专家区以主模型的专家数为上限、按使用填充，每层在主机上路由，与以前相同；默认在显卡有空间时容纳主模型和草稿头的全部专家 |
| `CMF_QWEN_PROMPT_GROUPED=0` | 提示块的专家走展开的平面和 cuBLAS 批量 GEMM，与以前相同；默认直接从原始槽位做分组 f16 张量核心 GEMM（sm_80 及更新） |
| `CMF_QWEN_HOST_FALLBACK=0` | 显卡拒绝 Fast Code 栈时停止进程，而不是改在主机上运行 |
| `CMF_QWEN_LOOPS=N`（`--loops N`） | 旁边带循环适配器的 Qwen4-35B-A3B 文件第 12–27 层的遍数；1 为原模型。默认：适配器自带的遍数 |
| `CMF_QWEN_LOOP_KV=per_loop\|last_loop`（`--kv-cache`） | 这些层的状态每遍一套（默认，与适配器训练时一致）或只保留一套：此时提示词逐个 token 读取，且不运行草稿回合 |
| `CMF_QWEN_LOOP_MTP=0` | 循环下不运行草稿回合 |
| `CMF_QWEN_PDL=0\|1` | Qwen4-35B-A3B 的程序化依赖启动。compute capability 12.0 起默认开启 |
| `CMF_QWEN_PROMPT_FP4=0\|1\|2` | 提示词块的 NVFP4 专家：输入为 f16（0），或在 FP4 张量核心上以一项或两项表示。默认 2 |
| `CMF_QWEN_QSA_UNION=0`、`CMF_QWEN_SCAN_TC=0`、`CMF_QWEN_SCAN_B=0`、`CMF_QWEN_HC_UF=0` | 提示词：稠密注意力；f32 的 delta 规则，或每步一个 token；超连接的折叠改为单独的 GEMM 和启动 |
| `CMF_QWEN_CUDA_CHUNK=N` | 该模型每块的提示词行数（`CMF_CUDA_BATCH` 对其无效）：36 GB 及以上 8192，以下 4096，26 GB 以下按层优先提示词为 2048（否则 1024） |
| `CMF_QWEN_DFLASH_KEEP=P` | DFlash 一轮只保留成立概率不低于该值的草稿。默认 0.4 |
| `CMF_DFLASH=0`、`CMF_DFLASH_PICK=mtp` | Qwen4-35B-A3B 不使用旁边的 DFlash 文件；由 MTP 头起草。Apple M5 上也会自动使用该文件，其他不用 CUDA 的显卡需设 `CMF_DFLASH=1` |
| `CMF_NLL_SERIAL=1` | `cortiq loglik` 和困惑度路径对 Fast Code 堆栈逐个解码步骤打分，而不是在显卡上按提示词分块 |
| `CMF_DSV41_ROWS=N` | DeepSeek-V4.1 每次调用的提示词行数：CUDA 默认 512（最多 1024），wgpu 默认 64（最多 256） |
| `CMF_NC_CTX=N` | NemoChonk 的窗口，显卡和服务器共用：否则用 `CMF_MAX_SEQ`，默认 16 384 |
| `CMF_NC_SPEC=0`、`CMF_NC_MTP=0` | NemoChonk（CUDA 与 Vulkan）不用草稿；只用提示词查找。`CMF_NC_MTP=<路径>` 指定草稿文件 |
| `CMF_NC_MTP_K=N` | NemoChonk 的 MTP 头每轮给出的草稿数，1 到 7。默认只要该头自身的把握值得一个草稿和一行校验在本机的开销，就继续起草；两项开销都在回答过程中测得。多张显卡且有专家在主机上时为 1 |
| `CMF_NC_MTP_MAX_K=N` | 按把握决定草稿数时每轮的上限（默认 5） |
| `CMF_NC_CPU_EXACT=0\|1` | NemoChonk `q4tp` 未命中时的精确 AVX2+FMA float CPU 解码（在支持 AVX2+FMA 的 x86_64 上默认开启） |
| `CMF_NC_CPU_THREADS=N` | 计算不在显卡上的 NemoChonk 专家的处理器线程数（不含调用线程）：机器有 40 个以上线程时默认为一半减一，否则最多 10 |
| `CMF_NC_HOST_GB=N` | 为不在任何显卡上的 NemoChonk 专家保留的内存（GB；CUDA 与 Vulkan，Linux）：有路由画像时在后台一次读入，此后不再读磁盘。默认在文件大于页缓存容量、且仍有五分之一内存空闲时保留全部；`0` 关闭 |
| `CMF_NC_WGPU_HOST=0` | Vulkan：不在显卡上的 NemoChonk 专家读入显卡，与 0.9.60 及以前相同；默认由处理器计算 |
| `CMF_NC_PROMO_Q=N`、`CMF_NC_PROMO_PREFILL_Q=N` | 每一步、每个提示块最多可把多少个专家移入已满的 NemoChonk 缓存：CUDA 为每张卡同时排队的数量（8 和 48），Vulkan 为每层的数量（4 和 16） |
| `CMF_NC_PREFETCH=0\|1` | NemoChonk 零样本前瞻专家预取（默认关闭：复制会拖慢显卡；开启时使用 `CMF_NC_PREFETCH_M=16`，`CMF_NC_PREFETCH_MIN_LAYER=16`） |
| `CMF_NC_CACHE_AGE=N` | NemoChonk 的专家缓存每个槽位每 N 次选取就把使用计数减半：N 越小，越快适应话题变化，搬运的专家也越多（默认 160） |
| `CMF_NC_PIN=P` | 每层缓存中使用最多的 P % 专家始终留在显卡上，加载后其文件页归还系统，使页缓存保存由主机计算的专家（需要路由配置文件；默认 0：关闭） |
| `CMF_NC_FULL_EXPERTS=1` | `cortiq convert` 保留 NemoChonk 的失效神经元。默认写入专家时去掉 `w2` 中整列为零的神经元，Flash 文件因此小 15 %，回答不变；这样的文件需要本版本或更新的版本才能打开 |
| `CMF_HOST_AVX512=0` | 主机上的专家行不使用 AVX-512，改用原来的 AVX2 和 FMA（默认：处理器支持时使用 AVX-512） |
| `CMF_NC_PDL=1` | NemoChonk 的内核在前一个内核结束之前启动，并在显卡上等待（programmatic dependent launch，计算能力 9.0 及以上；尚未测量，默认关闭） |
| `CMF_NC_PROFILE=<路径>`、`CMF_NC_PROFILE_SAVE=<路径>` | 加载/保存 NemoChonk 路由画像以预热显存缓存槽位（自动加载 `<model>.nc_profile`；`0` 关闭） |
| `CMF_NC_DYNAMIC_SLOTS=0\|1` | 加载路由画像后，每层获得的显存缓存槽位数等于该层专家在所有层最常用专家中的个数（默认开启；0：各层相同） |
| `CMF_NC_ROUTE_FIRST=0` | NemoChonk 像以前一样在注意力投影之后才选择该层专家 |
| `CMF_NC_SPLIT_SHARED=0` | NemoChonk 的共享专家留在第一张显卡上；默认在三张及以上显卡时由其余显卡各存一部分行 |
| `CMF_NC_STAT=1` | 每 64 步打印一次 NemoChonk 解码步骤的时间分布 |
| `CMF_NC_KT=N` | 对 NemoChonk 每第 N 个草稿轮次的每个内核计时；配合 `CMF_KT_LINE=1` 为每次启动打印一行：显卡、内核、开始时间和时长（微秒） |
| `CMF_NEMOCHONK_VISION=<路径>` | NemoChonk 的图片文件不在模型旁边时使用；`0` 关闭图片 |
| `CMF_NC_IMAGE_MAX_SIZE=N` | 图片最长边的像素数，默认 1024 |
| `CMF_DSV41_CTX=N` | 显卡上 DeepSeek-V4.1 缓存所按的位置数，否则用 `CMF_MAX_SEQ`，默认 32 768 |
| `CMF_DSV41_SPEC=N` | 固定 DeepSeek-V4.1 每次调用 N 个草稿；0：不加载草稿器。流式加载专家的显卡只有在要求时才加载草稿器：给出 N，或 `auto` 按轮次计时选数量（否则其空间留给专家；RTX PRO 6000 上 192 专家裁剪用草稿 52.8 tok/s，不用 63.7）。不设：取每毫秒落地 token 最多的数量（`CMF_DSV41_SPEC_STAT=1` 打印各轮） |
| `CMF_DSV41_PROFILE=<路径>` | DeepSeek-V4.1 固定专家和填充 RAM 层所依据的路由画像，最热的优先（`CMF_QWEN_PROFILE` 的格式）；默认为模型旁的 `<文件>.profile`，没有时每层平均分配 |
| `CMF_DSV41_PIN=0` | 流式加载时显卡的槽位全部作为最近所选专家的缓存，RAM 层按全部专家估算；默认情况下调用用不到的槽位按路由画像从最热的开始长期固定专家，RAM 层保存其余专家，放不下时保存其次最热的（加载时填好；提示词逐层走过时，最近所选专家的缓存一次也命中不了） |
| `CMF_DSV41_STREAM=1` | 即使全部能放进显卡，DeepSeek-V4.1 的路由专家也走槽位 |
| `CMF_DSV41_CARDS=0` | DeepSeek-V4.1 在 `CMF_CUDA_DEVICES` 列出多张卡且专家流式加载时：第一张之后的卡不存放专家。默认它们长期存放第一张卡之后最热的专家（每张卡留出 `CMF_DSV41_CARD_RESERVE_MB`，默认 768），并在本卡上计算自己的选择 |
| `CMF_DSV41_HOST=1` | 没有任何卡持有的 DeepSeek-V4.1 选择在主机核心上计算（来自 RAM 层或文件），而不是复制到第一张卡的槽位：在 4x V100 上每次选择约 0.9 ms，经总线约 3 ms |
| `CMF_DSV41_HOST_EXACT=0` | 主机的解码选择走 int8 行内核（激活按行量化，较大的保持 float），而不是 float 内核：14 核 Xeon 上每次选择 0.56 ms 对 1.46 ms |
| `CMF_DSV41_HOST_THREADS=N` | 这些选择的主机线程数；默认主机线程数减一，16 线程及以上取一半 |
| `CMF_DSV41_SPREAD=0` | 多行的 DeepSeek-V4.1 调用把所有选择都放进第一张卡的槽位。默认专家卡的专家在该卡上用复制过去的调用行计算；其余专家中，每层被选最多的（该层在未固定槽位中的份额）以及行数超过 `CMF_DSV41_HOST_ROWS`（64）的放进第一张卡的槽位并为回答保留，其他在主机核心上计算 |
| `CMF_DSV41_CALL_SLOTS=N` | 第一张卡上 DeepSeek-V4.1 调用构建专家并缓存提示中每层被选最多的专家所用的槽位数；默认足以容纳一次调用中一层的全部选择的两倍；其余槽位按路由画像固定 |
| `CMF_DSV41_DEAL=W` | 按路由画像热度，将 DeepSeek-V4.1 专家按各卡槽位容量的 `W` 次方比例（如 `0.4`）分配到多张卡 |
| `CMF_DSV41_RAM_GB=G` | DeepSeek-V4.1 流式专家的 RAM 层为 G GB；显式指定时可覆盖默认的主机空闲内存一半上限 |
| `CMF_DSV41_RAM_RAW=1` | 在 `CMF_DSV41_HOST=1` 时以原始文件字节保存主机 RAM 层而不解包（默认关闭） |
| `CMF_DSV41_TAIL_WARM_GB=G` | 在填充 RAM 层后按文件偏移顺序将最多 `G` GB 最热的剩余磁盘专家预热至 OS 页缓存，同时保持 `MemAvailable >= 20 GiB`（默认 `0` 关闭） |
| `CMF_DSV41_EVICT_LOADED=0\|1` | 通知 OS 页缓存释放已复制到 GPU 显存或冻结 RAM 层的文件页；启用 `TAIL_WARM_GB > 0` 或 `RAM_RAW=1` 时默认开启 |
| `CMF_DSV41_DISK_PREFAULT=0\|1` | 在主机矩阵向量乘之前对非 RAM 冷磁盘专家并发执行 `mincore` + `pread` 与 PTE 预接触；默认开启 |
| `CMF_DSV41_HOST_AVX2=0`、`CMF_DSV41_HOST_FMA=0`、`CMF_DSV41_HOST_BATCH=0` | 主机精确 FP32 AVX2/FMA3 `q4tp` 点积内核及两阶段批量 gate/up 与 down 调度；CPU 支持时默认全部开启 |
| `CMF_DSV41_UNIQUE=1` | 在调用中按层对重复的主机专家选择去重（默认关闭） |
| `CMF_DSV41_HOT=N` | 将对话中被选择 `N+` 次的主机专家异步提升至未固定的 GPU 槽位（`CMF_DSV41_HOT_RAM_ONLY=0` 允许提升磁盘专家；`CMF_DSV41_HOT_CARD0=1` 启用卡 0 提升；`CMF_DSV41_REMOTE_LRU=K` 为每张远端卡预留 `K` 个动态槽位，默认 `0`） |
| `CMF_DSV41_KS=8\|16` | 解码行专家启动中每个 tile 的 warp 数；计算能力 8.0 以下默认 8，8.0 起为 16 |
| `CMF_DSV41_STREAM_KD=0`、`CMF_DSV41_COMPACT0=0`、`CMF_DSV41_VERIFY_VDOT=0\|1` | 同编解码流式专家统一调度、小批次卡 0 选择压缩以及多行验证调用的 VDOT 路径 |
| `CMF_DSV41_STATS=1` | 每 64 行报告一次 DeepSeek-V4.1 解码选择在哪里计算（第一张卡、各专家卡、主机） |
| `CMF_HYB_VDOT=0`、`CMF_HYB_VRAW=0` | 计算能力 8.0 以下，解码行专家 tile 回退到模拟 `mma`（`VDOT=0`）或绕过原始 `q4tp` 解包路径（`VRAW=0`）；sm_70/75 上默认均开启 |
| `CMF_HYB_WMMA=0\|auto\|exact\|fast` | 用 Volta 张量核心计算 int8 与 `q8_2f` tile：`exact` 把一行表示为两个 FP16 平面（22 位），`fast` 为一个（11 位），`auto` 在 4 行以内精确、5–16 行快速，`0` 为模拟 `mma`（计算能力 7.x 默认 `exact`） |
| `CMF_DSV41_PDL=0\|1` | DeepSeek-V4.1 的 programmatic dependent launch。默认从 compute capability 9.0 起开启 |
| `CMF_DSV41_PROF=1` | DeepSeek-V4.1 在显卡上各阶段的计时，以及专家的命中和加载 |
| `CMF_DSV41_CARD_TRACE=1` | DeepSeek-V4.1 每次调用向显卡要什么，以及调用为何转到主机 |
| `CMF_DSV41_DEV=0` | `CMF_GPU=wgpu` 下的 DeepSeek-V4.1 不用设备流水线：像以前一样逐层运行 |
| `CMF_HYB_RAM_TIER=0` | 不设锁页专家的 RAM 层：显卡上没有的从页缓存读取 |
| `CMF_CUDA_PREC=fast\|tf32\|exact` | 提示的精度，见上 |
| `CMF_CUDA_BATCH=N` | 每块的提示行数，默认 1024 |
| `CMF_GPU_VRAM_MB=N` | 权重预算，代替显卡内存减 2 GB |
| `CMF_O1=off` | turbo 文件在任何长度都用精确注意力 |
| `CMF_CUDA_PROF=1` | 提示和词元各阶段的计时，每阶段后等待 |
| `CMF_CUDA_CACHE=DIR` | 编译后 PTX 的存放位置，默认 `~/.cache/cortiq/cuda` |
| `CMF_GRAPH_SPEC=0` | 不用草稿的混合模型 |
| `CMF_O1_SPEC=0` | turbo 文件封口之后不用草稿 |
| `CMF_O1_CHUNKS=0` | 混合分支和 Dory 先整段读完 turbo 提示再封口（0.8.70 的方式） |
| `CMF_O1_FAR_GPU=0` | 封口的远场累加在主机上计算 |
| `CMF_O1_PREFIX_MAX=N` | 长提示的前 `N` 行精确读取，不按显卡自动选择 |
| `CMF_CUDA_MEM=1` | 每个计划、每块提示和每第 256 个词元之后显卡占用的内存 |
| `CMF_HYB_WD_MB=N` | 提示块的权重展开所用的分段大小（MiB），默认 64 |
| `CMF_HYB_ATT_ROWS=N` | 提示块每次注意力 GEMM 处理的行数，默认 128 |
| `CMF_HYB_KT=N` | 混合模型第 N 个词元的内核时间 |
| `CMF_KV_REUSE=0` | 聊天的每一轮都从头读取 |
| `CMF_DFLASH=1` | 文件旁的 DFlash 边车为它赢得的轮次写草稿（`CMF_DFLASH_PICK=dflash\|mtp` 固定其中一个）。显卡装得下两个文件时，Muse Glimmer 会自动使用它；`CMF_DFLASH=0` 关闭 |
| `CMF_DFLASH_KEEP=P` | Muse Glimmer：只要一个草稿连同它之前的全部草稿成立的概率不低于 `P`，就为它验证一行（CUDA 默认 0.25，Vulkan 默认 0.4；0 表示验证整块） |
| `CMF_HYB_HEAD_TC=0\|1` | `q8_2f` 输出头在张量核心上计算：一次验证的所有行只读取一遍权重，并与 DFlash 草稿器共用显卡上的同一份副本（Muse Glimmer 默认开启） |
| `CMF_HYB_NORM_SPREAD=0\|1` | 解码行的 sandwich norm 分散到多个 block（Muse Glimmer 默认开启） |
| `CMF_BATCH_Q2=0\|1` | Vulkan：提示词中的两位矩阵在矩阵单元上计算，验证时每四行只读取一遍权重（Muse Glimmer 默认开启） |
| `CMF_BATCH_DEC=0\|1` | Vulkan：验证各行的注意力使用与普通 token 相同的内核并行计算（Muse Glimmer 默认开启） |
| `CMF_CUDA_DEBUG=1` | 图被拒绝的原因，以及退出时的解码和提示汇总 |
| `CMF_DORY_CUDA=0` | 在 `CMF_GPU=cuda` 下让 Dory 走 CPU |
| `CMF_DORY_BIG=0` | Dory 的提示走张量核矩阵向量乘，每次 16 行 |
| `CMF_DORY_KT=N`、`CMF_DORY_KT_AT=P` | Dory 第 N 个词元、位置 P 处提示块的内核时间 |
| `CMF_DORY_ATT_ROWS=N` | Dory 提示块每次注意力 GEMM 处理的查询行数，默认 128（512：0.8.71 的做法） |
| `CMF_NVG_ENC=cuda\|wgpu` | NVG 编码器的后端，可与引擎的后端不同 |
| `CMF_NVG_CALIB=engine` | NVG 转换的校准走引擎的捕获钩子 |
| `CMF_NVG_CUDA_POOL_GB=N` | NVG 编码器保留的空闲显存缓冲，默认 24 GB |
| `CMF_NVG_GDN_HIST_GB=N` | NVG 训练器 GDN 状态历史的上限，默认 16 GB |
| `CMF_NVG_ACACHE_GB=N` | NVG 训练器从一步的前向保留给重算用的秩激活，默认 7 GB，0 为不保留 |
| `CMF_NVG_GDN_REV=kernel` | NVG 训练器的 GDN 反向扫描逐位置进行，而不是按块 |
| `CMF_NVG_GDN_CHUNK=N` | 该扫描每块的位置数，默认 64，最多 256 |
| `CMF_NVG_JOBS=N` | NVG 转换中一层同时编码的张量数，默认 3 |
| `CMF_NVG_CUDA_LANES=0` | NVG 编码器的线程都走后端的同一条流（在显卡上不重叠） |
| `CMF_NVG_CAND_THREADS=0` | 一个张量的两个候选依次构建 |
| `CMF_NVG_GV=device` | NVG 按列搜索的翻转在显卡内核里做，而不是在主机上 |
| `CMF_NVG_GV_WS=N` | 该内核的块的线程数，默认 256 |
| `CMF_NVG_PROF=1`、`CMF_NVG_KT=N` | NVG 训练器各阶段的时间；其第 N 步的内核时间 |

## 限制

- 覆盖五类架构：Spark 类稠密堆栈（在 A40 上测量）、Qwen3.5 系列混合模型和 Dory（在 RTX 3090 上测量）、
  Fast Code 堆栈以及 DeepSeek-V4.1-Flash（在 A100 上测量）。Dory 的 q8_2f 文件走 CPU。其他 MoE 和 Gemma 类堆栈在 `CMF_GPU=cuda` 下走 CPU，而不是 wgpu。
- 稠密分支整段读取 turbo 提示：封口之前它的 K/V 行都在显卡上（64 000 词元时 8.2 GB，wgpu 路径为
  4.5 GB）。混合分支和 Dory 读提示都不超出封口时的内存。已封口对话的新一轮会把对话重新读一遍，wgpu
  路径也是如此。
- 草稿在混合分支和 Fast Code 堆栈上运行，不在稠密分支上。
- NVG 训练器和转换器覆盖 Qwen3.5 系列（GDN 混合器、门控注意力），与 wgpu 相同。
- 需要 CUDA 12 或 13 的 toolkit。NVIDIA 已在 13 中移除早于 Turing 的显卡（Volta、Pascal），它们需要 12。
- 解码受自身运算限制：在 A40 上约 350 GB/s 的权重，而只加载权重的内核为 500
  （`scripts/cuda/bench/mv_bench.cu`）。

得出这些数据的运行：`scripts/cuda/`（pod 脚本、提示、内核基准）。
