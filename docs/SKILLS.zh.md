# 技能：一个文件里的专家集群

*语言：[English](SKILLS.md) · [Русский](SKILLS.ru.md)*

一个 `.cmf` 文件可以携带一个共享主干（backbone）加任意数量的**技能**——
从真实微调检查点移植来的替换张量集合。运行时读取技能张量来*替代*主干张量
（从不相加，也从不组装第二个模型），因此切换专家是免费的：同一个 mmap、
同样的内存、相同地址上的不同权重。提示词可以自动路由到合适的技能——文件
自己知道哪位专家最匹配，无需训练门控，也无需外部路由器。

## 术语——需要知道的三个词

- **主干（基座模型）**——用 `cortiq convert` 转换成 CMF 的普通 LLM。
  它是模型的共享权重，*不含*技能；技能存放在同一文件中，激活时替换其
  部分张量。
- **技能**——一组替换张量（"这些层的 FFN 用专家权重，其余来自主干"）
  加上约 4 KB 的路由描述符，让文件能识别"这个提示词属于我"。
- **供体（donor）**——*同一主干的微调检查点*（SFT 或已合并的 LoRA），
  技能可以从中现成提取。供体不是另一个模型（"编程模型"、"哲学模型"）：
  从 continued-pretrain 亲缘模型移植是行不通的，下文有实测。

## 技能从哪里来：两条路径

**路径 1——只有数据集，没有供体：`cortiq skill bake`。** 只要有主干和
领域文本（语料、基准任务），引擎就能自己找出相关神经元。这正是
imatrix 式"点亮"直觉的完整版：让语料流过模型，观察哪些 FFN 神经元承载
任务——但掩码不是按"或"累加，而是*训练*出来的（按 DTG-MA 做 L1
正则——USPTO 申请 19/452,464，[PATENTS.md](../PATENTS.md)），因为实测表明未经训练的 top-K 点亮会摧毁质量（PPL 59 对 11.9，
见下文）。训练出的掩码丢弃噪声神经元——模型在该领域先*变好*——然后
最后几层对精确教师做抛光（FCD）。全程不需要第二个模型。

**路径 2——现成供体：`cortiq skill add`。** 如果有人已经微调过你的
主干（text-to-SQL 微调、俄语 SFT），则完全无需训练："点亮"已经由供体
作者完成——他们的微调就是训练结果。剩下的是提取变化部分：每个供体张量
与主干比较，微调没碰过的丢弃（`--min-delta`），变化了的作为技能移植进
文件。笔记本上几分钟，不需要 GPU。

两条路径的终点相同：文件获得一个带 id、名称和路由描述符的技能，
`skill list` 能看到它，`--quality` 把实测结论写进注册表。

### 常见问题

**主干是包含掩码/技能的权重吗？** 不是。主干是共享模型权重；技能和
掩码是同一文件中的独立目录项，技能激活时运行时读取它的张量而非主干的。

**不训练怎么从供体里提取相关权重？** 训练已经发生了——就在供体里。
我们不在供体中寻找"技能神经元"，而是取*差异*：参考解码器测量每个张量
相对主干的相对变化，只保留微调改动过的张量。阈值即 `--min-delta`。

**没有供体怎么办？** 走路径 1：数据集 → `skill bake` → 训练掩码 +
抛光。这正是"跑 50 道基准题得到一个 swe-skill"的场景：把文本交给
`--files`，其余由引擎完成（下文有真实运行日志）。

**技能能在人与人之间分享吗？** 能。技能是 `.cmf` 内的目录项；可以
整个文件连同集群一起交付，而在同一主干的文件间搬移单个技能是目录操作
（无需重算权重）。skill-hub 正是这个设计指向的方向。

以下所有内容都可以用三条命令在 Hugging Face 的真实检查点上复现；提示词与
评测文件在 [`docs/skills-demo/`](skills-demo/)。测量环境：`cortiq` 0.3.4+，
主干为 Qwen2.5-0.5B-Instruct（q8）。

## 演示：一个文件，四种人格

```sh
# 1. 主干
cortiq convert --model Qwen/Qwen2.5-0.5B-Instruct --quant q8 --output swarm.cmf

# 2. 三个技能，移植自同一基座的真实微调
cortiq skill add swarm.cmf --from vindows/qwen2.5-0.5b-text-to-sql-merged \
  --id sql --name "SQL assistant" --prompts docs/skills-demo/prompts-sql.txt

cortiq skill add swarm.cmf --from Vikhrmodels/Vikhr-Qwen-2.5-0.5b-Instruct \
  --id ru --name "Русский ассистент" --prompts docs/skills-demo/prompts-ru.txt \
  --quality docs/skills-demo/eval-ru.txt

cortiq skill add swarm.cmf --from ewre324/ewre324-Thinker-Qwen2.5-0.5B-Instruct-Reasoning \
  --id thinker --name "Step-by-step verifier" --prompts docs/skills-demo/prompts-think.txt
```

`skill list` 显示文件现在携带的内容：

```
3 skill(s):
  sql        SQL assistant            72 tensor(s), 314.3 MB, layers [0..23], routable
  ru         Русский ассистент        72 tensor(s), 314.3 MB, layers [0..23], routable
      quality: {"backbone":11.875,"overlaid":11.027,"metric":"ppl","file":"eval-ru.txt"}
  thinker    Step-by-step verifier    72 tensor(s), 314.3 MB, layers [0..23], routable
```

一个 1.45 GB 的文件，替代四个各 479 MB 的独立模型（1.9 GB）；一个
mmap，人格切换在加载时零开销——技能张量就是普通的目录条目，运行时
指向它们而不是主干条目。

## 可测量的提升

**路由：6/6，全部是路由器从未见过的提示词。** 文件把新鲜提示词路由到
正确的专家，误差余量 3–5 倍（`E = ‖r−BBᵀr‖²/‖φ‖²`，越低越接近）：

```
$ cortiq route swarm.cmf -p "Show me the SQL to find orders with no matching invoice."
  sql      E = 0.0016   ← 胜者
  thinker  E = 0.0073
  ru       E = 0.0112

$ cortiq route swarm.cmf -p "Расскажи, как приготовить сырники из творога."
  ru       E = 0.0050   ← 胜者
  thinker  E = 0.0168
  sql      E = 0.0204

$ cortiq route swarm.cmf -p "Verify step by step whether 91 is divisible by 7 and by 13."
  thinker  E = 0.0047   ← 胜者
  sql      E = 0.0165
  ru       E = 0.0190
```

**`ru`：俄语散文困惑度 −7.1%**，在烘焙时记录进文件自己的注册表
（留出俄语文本上主干 11.88 → 叠加后 11.03）。生成质量的差异肉眼可见：
主干输出循环矛盾的要点列表，技能写出连贯有结构的散文。

**`thinker`：验证而不是断言。** 问 *"Is 17077 a prime number?"*——主干
自信地编造出错误的因数分解（`17077 = 3 × 5699`，这是错的：17077 是
素数）；技能则开始系统地检查整除性。同一个文件，`--skill thinker`。

**`sql`：text-to-SQL 结构。** 对模式问题，技能用窗口函数和 CTE 作答，
而主干只写平铺的 join。

关于指标，说句实话：困惑度适合衡量*改变领域分布*的技能（比如 `ru` 之于
俄语文本）。对指令风格的 SFT 供体（`sql`、`thinker`），收益在*生成行为*
而非文本似然——请用 A/B 生成或任务准确率来衡量它们，不要惊讶于手写语料
上的 PPL 持平甚至略差。`--quality` 把你实际测到的东西记进注册表；它绝不
会默默给技能背书。

## 使用技能

```sh
cortiq run swarm.cmf -p "..."                      # 自动路由：文件自己挑选专家
cortiq run swarm.cmf -p "..." --skill thinker      # 显式固定某个技能
cortiq run swarm.cmf -p "..." --skill none         # 强制主干
cortiq route swarm.cmf -p "..."                    # 为所有技能打分
cortiq explain swarm.cmf --prompt "..."            # 路由 + 首词元分布
cortiq run swarm.cmf -p "..." --blend auto         # 前 2 名的软叠加
cortiq run swarm.cmf -p "..." --route-dynamic --trace   # 逐词元切换
```

`--blend auto` 以 softmax(−E/T) 权重混合前 2 个技能——一条克罗地亚语的
算术验证提示词恰好落在 `ru` 与 `thinker` 之间，约 50/50。
`--route-dynamic` 随上下文演化*在流中*切换活跃技能；配合 `--trace` 可以
看到全程（一条俄语+SQL 的混合提示词恰在生成 `… WHERE o.id IS NULL` 时
从 `thinker → sql` 切换，随后回到主干做俄语解释）。切换阈值有滞回保护；
若你的技能彼此靠得更近，用 `CMF_ROUTE_EON` / `CMF_ROUTE_EOFF`
（激活 / 放弃的 E）调节。

带数字的真实逐词元轨迹（`--trace`，混合提示词"Найди в базе всех
клиентов без заказов: напиши SQL-запрос и объясни его по-русски"，
`CMF_ROUTE_EON=0.9 CMF_ROUTE_EOFF=1.0`）：

```
  #  词元         技能        E
  0  Вот          —           —       开头几个词元：路由器累积 φ-EMA
  7  ,            —           0.857   E < EON(0.9) → 切入
  8  который      thinker     0.857   thinker 激活
 23  sql          thinker     0.662   E 谷底——SQL 代码块
 31  c            thinker     0.834   俄语解释：E 上升……
 47  ет           thinker     0.865   ……但 E < EOFF(1.0)——滞回保持
```

把这些数字当作裕量来读：切入（0.857 对阈值 0.9）与退出（0.865 对
1.0）之间还有约 0.13 的空间——不会抖动。默认阈值（EON 0.62 /
EOFF 0.74）偏保守：这个集群的 E 谷底是 0.662，未调参的文件会诚实地
留在主干上。当你的技能 φ 统计离实际提示词更远时，调高这两个阈值。

## NVIDIA 显卡上的技能（CUDA）

上面所有施加技能的方式都能在 CUDA 后端（`--features cuda`、`CMF_GPU=cuda`）上运行，被覆盖的层不会退回主机：

| | 在显卡上 |
|---|---|
| `--skill <id>` | 图读取技能的张量代替主干的张量，使用技能自己的编码 |
| `--blend` | 混合的 f32 工作张量一次性以 q8_2f int8 块的形式放到显卡上 |
| `--route-dynamic` | 图保留路由层的那一行，φ 每个 token 都更新；切换时在新权重下重新读取上下文 |

```sh
cortiq skill apply base.cmf code.skill.cmf --overlay -o base+code.cmf   # 主干和技能在一个文件里
CMF_GPU=cuda cortiq bench base+code.cmf --skill code                     # 带技能的速度
CMF_GPU=cuda cortiq serve base+code.cmf --skill code                     # 每个请求都走该技能
```

`--overlay` 把技能的张量以 `skill.<id>.*` 写在主干张量旁边：不加 `--skill` 时文件就是主干，每个主干张量逐字节相同；
加上则是专家模型。物理碎片整理过的技能（张量形状不同）不能放在主干旁边，命令会按名称拒绝；这样的技能请不加
`--overlay` 施加。

### 在显卡上烘焙

`cortiq skill bake` 也能在 CUDA 上运行（`CMF_GPU=cuda`）。Qwen3.5 类模型的 Phase A 一步是显卡上的一次常驻计算：
上传 token id，下载每行的损失和掩码梯度。在 A40 上，0.8B 一步（64 条记录 × 128 个 token）0.2 秒，4B 一步（32 条
记录）0.6 秒；GDN 层在主机上运行的 Vulkan 路径，0.8B 一步需要 30–41 秒。

该方法在未参与烘焙的留出数据上的效果（通过显卡上的 `serve --skill` 进行贪心解码）：

| 任务 | 模型 | 不带技能 | 带技能 |
|---|---|---:|---:|
| 短文本情绪，6 个标签，2000 条测试文本 | Qwen3.5-0.8B q4tp | 38.3 % | 64.1 % |
| 同上 | Qwen3.5-4B q4tp | 55.7 % | 71.0 % |
| Cortiq-Coder 回答，40 条测试记录 | Qwen3.5-0.8B q4tp | 回答 PPL 2.728 | 2.685 |
| 同上 | Qwen3.5-4B q4tp | 回答 PPL 1.908 | 1.867 |

这些技能是用旧的梯度烘焙的（见下文）；在代码上提升很小。
FCD 校正在最后两层、一两步内有效；Adam 的第一步会把每个权重移动整个学习率，所以学习率要小（或用 `--fcd-optim sgd` 配合笔记本中的 2e-4–5e-4）：0.8B 用 3e-6（留出集
回答 token 准确率 84.2 → 86.2 %；用 1e-5 时降到 73 %），4B 用 1e-6（一步：69.8 → 71.0 %；3e-6 已经有害）。留出集 PPL
不等于标签准确率：4B 上训练 1500 步掩码使它从 1.461 降到 1.436，准确率却从 69.8 % 降到 68.5 %，所以按准确率选择掩码。

### 穿过注意力的梯度

`--through-attn` 让掩码梯度穿过每个冻结的注意力分支，与 DTG-MA 笔记本中的 autograd 一致。没有它，后面的位置（回答）
不会通过它从前面位置（提示）读到的内容回传梯度：技能学会了回答的格式，却学不会该把什么搬进回答。L1 较强时，大多数
门控会降到 0.5 以下，但仍然承载着功能，所以这样的掩码要保持软性（`--tau 0.001`）：按 0.5 的硬截断会把它抹掉。专利 2
的常微分方程任务，Qwen3-0.6B（f16，300 道模板方程，对原始提示贪心生成 32 个 token；100 道使用训练系数的测试方程，
100 道使用训练中从未出现的系数）：

| | 训练系数 | 新系数 |
|---|---:|---:|
| 基础模型，聊天模板，300 个 token | 61 % | 46 % |
| 技能，τ 0.5 硬掩码 | 3 % | 0 % |
| 技能，软掩码 | 49 % | 5 % |
| 技能，软掩码，`--through-attn` | 84 % | 80 % |

在新系数上，技能解出了训练中系数有变化的四类方程的全部 80 道，而 `y'' + k²y = 0` 一道也没有解出：训练中只出现过 k = 1。
Qwen3.5-0.8B（q8_2f，技能在 RTX 3060 上通过叠加运行）连这一类也解出了：

| Qwen3.5-0.8B | 训练系数 | 新系数 |
|---|---:|---:|
| 基础模型，聊天模板，300 个 token | 66 % | 44 % |
| 技能，软掩码，`--through-attn` | 84 % | 96 % |

在 CUDA 上 `--through-attn` 走常驻步：510 步的烘焙在 Qwen3-0.6B 上用时 67 秒，在 Qwen3.5-0.8B 上用时 183 秒（RTX 3060），
技能的解码速度与基础模型相同。在独立显卡的 Vulkan 上（`CMF_GPU=1`）这一步同样常驻：同样的烘焙用时 97 秒和 127 秒，
留出数据上的最佳 PPL 相同。

```sh
cortiq skill bake model.cmf --files train.txt --held-files held.txt --held 16 --calib-chunks 127 --chunk 64 \
  --steps-a 510 --eval-every 34 --steps-b 0 --batch 4 --mask-init 2.0 --lr-a 0.1 --l1-init 0.56 --l1-step 0 \
  --tau 0.001 --through-attn --soft-fold --no-defrag --skip-runtime-gate --mask-name ode --output ode.cmf
```

### 专家混合模型上的技能

在 Qwen4-35B-A3B 中，每层的前馈部分由 256 个路由专家和一个共享专家组成，路由器为每个词元挑选其中几个。这里的
技能是每个专家的每个神经元一个增益（每个专家 512 个神经元：40 层共 5 263 360 个增益，技能文件 22 MB）。路由器
和所有权重保持不变；烘焙学到的是任务需要哪些专家的哪些神经元更响、更轻或关闭。训练步整体驻留在能放下该文件的
CUDA 显卡上（`CMF_GPU=cuda`；8 位文件用的是 96 GB 的 RTX PRO 6000），包括模型的 n-gram 表：

```sh
export CMF_GPU=cuda CMF_BAKE_A_STRICT=0 CMF_BAKE_RES_BF16=1
cortiq skill bake qwen4-35b-a3b-q8_2f.cmf --files train.txt --held-files held.txt --held-tags held_tags.jsonl \
  --held 192 --calib-chunks 3000 --chunk 2048 --length-buckets --drop-oversize --batch 1 \
  --record-start $'<|im_start|>system\nReasoning effort is set to off.' \
  --answer-after '<think></think>' --answer-end '<|im_end|>' --checkpoint-accuracy \
  --steps-a 6000 --eval-every 500 --steps-b 0 --mask-init 4.0 --lr-a 0.02 --l1-init 0 --l1-step 0 \
  --tau 0.001 --through-attn --soft-fold --no-defrag --skip-runtime-gate --mask-name onec \
  --checkpoint-dir ckpt --output onec.skill.cmf
cortiq skill apply qwen4-35b-a3b-q8_2f.cmf onec.skill.cmf -o qwen4-35b-a3b-1c-q8_2f.cmf
```

增益属于烘焙它的那个基座。8 位基座的增益在 `q4tp` 文件上得到 93.8 % 的完整答案，在 `q2tp` 上为 57.6 %，因此要
从 8 位检查点出发在每个基座上继续烘焙（这里是 750 步和 3 000 步），并从该基座自己的检查点导出技能：

```sh
cortiq skill bake qwen4-35b-a3b-q4tp.cmf ... --steps-a 750 --eval-every 250 \
  --mask-from ckpt/phase-a-step-6000.json --checkpoint-dir ckpt-q4tp --output tmp.skill.cmf
cortiq skill export qwen4-35b-a3b-q4tp.cmf --base qwen4-35b-a3b-q4tp.cmf --id onec \
  --gains-from ckpt-q4tp/phase-a-step-750.json -o onec-q4tp.skill.cmf
cortiq skill apply qwen4-35b-a3b-q4tp.cmf onec-q4tp.skill.cmf -o qwen4-35b-a3b-1c-q4tp.cmf
```

`--mask-from` 在第一步之前用一行 `[loaded]` 打印载入的增益在该基座上的得分。`skill apply` 写入专家增益时不会
再次舍入权重：在 `q4tp` 或 `q2tp` 文件中，神经元的增益移动其 `up_proj` 行的尺度阶梯，权重编码逐字节不变；在
`q8_2f` 文件中，增益进入 `down_proj` 的列场。得到的文件在基座能运行的地方都能运行，速度与基座相同。

用 1C 查询语言技能实测
（[infosave/Qwen4-35B-A3B-1C-cmf](https://huggingface.co/infosave/Qwen4-35B-A3B-1C-cmf)）：192 段未参与烘焙的
留出对话；答案的每个词元都是模型在正确前缀之后的首选时才算对，按任务类型取平均。`cortiq run` 在 RTX PRO 6000
上的解码速度，括号内为带草稿头：

| 文件 | 完整答案，基座 | 写入技能后 | 答案 PPL | 带技能解码，词元/秒 |
|---|---:|---:|---:|---:|
| `q8_2f` | 27.62 % | 97.26 % | 3.67 → 1.01 | 127 (208) |
| `q4tp` | 28.81 % | 99.05 % | 3.79 → 1.01 | 197 (322) |
| `q2tp` | 19.05 % | 99.05 % | 4.59 → 1.02 | 195 (313) |

专家混合模型的烘焙只在 CUDA 上运行，没有 FCD 阶段（忽略 `--steps-b`），也不支持 `--mask-scope linear`。专家以
转置或管（`hot-bake`）形式存放的文件不接受增益技能，`skill apply --overlay` 会按名称拒绝这种技能：增益就在基座
自己的张量里。

#### 长记录

专家混合模型烘焙的一条记录可以是整页内容：最多 `CMF_BAKE_Q4_MAX_TOKENS` 个 token（65 536），全部在上下文里，
只给回答打分。对单文件的代码来说这种长度很常见，例如 1 万到 3 万 token 的 three.js 场景。一步训练这样放进
一张卡：

- **专家保持文件编码。** 一层的 257 个专家按文件存放的形式留在卡上（`q8_2f` 的 int8 码及行、列缩放，`q4tp`
  的半字节，`q2tp` 的两位码及组缩放），在该层使用前解码到一个共享平面，与主机路径读到的值逐位相同。8 位文件
  的专家在卡上占 32 GB，而 bf16 需要 65 GB。
- **模型自己的稀疏注意力。** 超过索引预算（Qwen4-35B-A3B 为 2 048 个 token）后，全注意力层读取索引为每个
  token 选出的块，用的是运行时解码的同一组内核（分数相同时卡上和主机上都取较早的块），再加上最后一个未完成
  块的尾部。分数及其梯度按查询行分块计算，每块分数平面不超过 `CMF_BAKE_Q4_TILE_KB`。
- **专家分段。** 路由专家和共享专家每次处理 `CMF_BAKE_Q4_BAND` 个 token；其增益的梯度按段累加。
- **层输入放在主机。** 当反向传播所需的逐层保存超过 `CMF_BAKE_Q4_SAVES_GB` 时，只保存每层的输入，放在锁页
  主机内存中，在下一层计算的同时由旁路流拷贝；反向时提前取回下一个要处理的层，从输入重新计算该层。卡上放不下
  的记录会被跳过，并在日志中记一行。
- **主机行的多线程读取。** 一条记录的 token 嵌入和 n-gram 表行由 `CMF_BAKE_Q4_GATHER_THREADS` 个线程同时读取；
  在卡计算当前记录时，下一条记录的表行已提前向磁盘请求。表行散布在约 25 GB 的映射中，页缓存装不下它的主机上，
  单线程读取每个 token 约 4 ms：18 000 token 的一步 87 s 中占 70 s。

在 RTX PRO 6000（96 GB）上以 8 位基座并训练 n-gram 表增益实测：32 582 token 的记录峰值占卡 86.5 GB，一步 34 s；
18 335 token 的记录一步 15.4 s；16 条留出记录（28.8 万 token）的一次评估用时 86 s。

| 参数 | 默认值 | 限制的对象 |
|---|---:|---|
| `CMF_BAKE_Q4_MAX_TOKENS` | 65536 | 一次运行接受的最长记录 |
| `CMF_BAKE_Q4_SAVES_GB` | 12 | 层输入转到主机之前卡上的逐层保存 |
| `CMF_BAKE_Q4_BAND` | 8192 | 专家一段的 token 数 |
| `CMF_BAKE_Q4_TILE_KB` | 524288 | 一块注意力分数平面（512 MB） |
| `CMF_BAKE_Q4_GATHER_THREADS` | 32 | 读取记录嵌入和 n-gram 行的线程数 |

记录最长 32 768 token 的运行使用 `--chunk 32768 --length-buckets --drop-oversize`：每条记录补齐到自身长度向上
取整到 32 的倍数，从不截断。`CMF_BAKE_RES_PROF=1` 打印一步的时间分布（前向、注意力、专家、重算、反向）以及主机读取各行所用的时间。

#### n-gram 表上的增益

Qwen4-35B-A3B 在一层中把一个 n-gram 表加到隐藏状态上：最近几个 token 的嵌入，经 `ple.key_proj` 和
`ple.value_proj` 投影。设置 `CMF_BAKE_Q4_PLE_GAINS=1` 后，烘焙除专家增益外还为该嵌入的每个通道（共 2 048 个）
学习一个增益，掩码规则和优化器相同。检查点把它们存为 `ple_logits`，所在层存为 `ple_layer`；`--mask-from` 把它们
带到下一个基座，`skill export --gains-from` 和烘焙本身的输出把它们写成这两个投影的增益，`skill apply` 将其并入
这两个投影的列缩放场（在所有 Qwen4 配置中两者都是 `q8_2f`），权重编码保持不变。不设置该变量时，检查点中的表
增益会被读取但不使用。

## 创建技能：真正重要的事

`cortiq skill add` 把**供体**检查点的张量移植进主干容器：

```sh
cortiq skill add <backbone.cmf> \
  --from <hf仓库或本地目录>       # 供体，同一架构
  --id <id> [--name "..."]        # 注册表身份
  --layers all|A-B|i,j,k          # 哪些层（默认全部）
  --tensors ffn|attn|all          # 哪些族（默认 ffn）
  --prompts file.txt              # 8+ 条示例提示词 → 路由子空间
  --quality held-out.txt          # PPL 门槛，记录进注册表
  --min-delta 0.02                # 丢弃微调没碰过的张量
  --skill-quant vbit --mean-bits 6  # 叠加层用更便宜的编码
  --output out.cmf                # 默认：原地重写
```

供体张量用主干自身的逐张量编码重新量化（q8 主干得到 q8 技能）；移植是
逐位忠实的：用主干*自己的*源检查点重新烘焙一个技能，PPL 变化恰好 +0.0%。

**选主干自身的微调作为供体。** 这是决定成败的唯一规则。FFN 张量与其
周围的注意力权重是协同适应的：

- **同一基座的 SFT / 合并 LoRA——可行。** 三个演示供体都是
  Qwen2.5-0.5B-Instruct 的微调；它们的 FFN 移植连贯且行为各异。
- **继续预训练的近亲——作为部分移植不可行。** 我们替你量过了：从
  Qwen2.5-**Coder**-0.5B-Instruct（形状相同、同一家族，但经过深度代码
  继续预训练的兄弟模型）移植 FFN（甚至 FFN+attention），得到 PPL 238，
  而主干是 2.6。它的权重与技能不携带的归一化层和词嵌入协同适应了。
  供体偏离到这种程度，你需要的是独立的模型文件，而不是技能。

**路由提示词**（`--prompts`）：8 条*听起来像该技能用户*的短提示词。
由它们拟合 φ(x) 统计量（2/3 深度处平均池化隐状态的均值 + 秩 2 PCA
基），存入文件头——每个技能约 4 KB，此后文件就能自己路由。替换非 FFN
张量的技能被排除在*动态*路由之外（静态 `--skill` 仍可用）——运行时会
就此告警。

## 资源：需要什么，在什么硬件上

**路径 2（`skill add`）很轻。** 完全不需要 GPU：

| 项目 | 成本 |
|---|---|
| 供体下载 | 一个 HF 检查点（0.5B 约 1 GB bf16），缓存于 `~/.cache/cortiq/hf` |
| 时间 | 笔记本上几分钟：量化移植张量 + 重写文件 |
| 内存 | ~主干大小 + 一个供体张量（供体经 mmap 流式读取） |
| 文件增长 | 仅移植的张量：q8 0.5B 上全层 FFN 技能 +314 MB（主干字节不变） |
| 技能的运行时开销 | 不激活时为零；激活的技能 = 主干同速（同形状、同内核） |
| 路由开销 | 提示词到 φ 层的一次 prefill |

**路径 1（`skill bake`）是 CPU 训练。** 烘焙持有模型的 f32 副本
（每参数 4 字节）加上仅限抛光层的优化器状态，因此上限由普通内存决定：

| 主干 | 烘焙内存（估算：4 B/参数 + 优化器） | 时间（M4，240+120 步） |
|---|---:|---:|
| 0.5B | ~3 GB | 8.8 分钟（实测） |
| 1–2B | ~6–10 GB | ~20–40 分钟 |
| 4B | ~18 GB | ~1.5 小时 |
| 7–8B | ~35 GB | ~3 小时 |
| 27B | ~115 GB——128 GB+ 的 Mac Studio，或在 CUDA 上用 torch 配方 | 一夜 |

语料：100–200 KB 领域文本即可（上文真实运行用了 82 个 256-token 块）。
要做"基准技能"，把题目和参考答案收集成文本文件传给 `--files`。

## 一条命令，不用 Python：`cortiq skill bake`

整个 DTG-MA 配方原生运行——掩码训练、FCD 精修和 defrag 烘焙，一条命令在
CPU 上完成（训练 GEMM 走与 prefill 相同的 Accelerate 路径；注意力被冻结，
反向传播只沿 FFN 链行进）：

```sh
cortiq skill bake backbone.cmf \
  --files docs/CMF_V2_SPEC.ru.md README.ru.md docs/COMPARISON.ru.md \
  --output rutech-specialist.cmf
```

一次真实的逐步运行——Qwen2.5-0.5B-Instruct（q8），语料就是本仓库的俄语
文档，Apple M4，**端到端 8.8 分钟**：

```
bake: 70 calib + 12 held chunks of 256 tokens | FCD last 4 layer(s)
baseline (full): 24.157
  [A] step  30: L1=0.015 pruned= 0% hard-PPL=23.648 (bottom 23.648@0%)
  [A] step  60: L1=0.020 pruned= 2% hard-PPL=21.110 (bottom 21.110@2%)   <- 去噪谷底
  [A] step  90: L1=0.025 pruned= 6% hard-PPL=22.778 (bottom 21.110@2%)
  [A] step 120: L1=0.030 pruned=10% hard-PPL=25.610 (bottom 21.110@2%)
  [A] step 180: L1=0.040 pruned=16% hard-PPL=49.659 (bottom 21.110@2%)   <- 过了谷底质量崩塌
[A] 314s: masked-PPL 21.110                                              <- 恢复谷底检查点
  [B] step  30: held-PPL 18.304
  [B] step  60: held-PPL 17.840
  [B] step  90: held-PPL 17.474
  [B] step 120: held-PPL 17.423                                          <- FCD 继续向下
=== bake: baseline 24.157 | mask 21.110 | mask+FCD 17.423 | pruned 2% -> SPECIALIST <= baseline
runtime gate (held-out, real engine): backbone 24.173 -> specialist 19.039 (-21.2%)
```

三个值得读两遍的结论：

- 训练副本与真实引擎一致（baseline 24.157 对 24.173）——烘焙优化的就是
  运行时供给的。17.4（f32 副本）与 19.0（写出的文件）之间的差距是训练后
  FFN 的 q8 再量化——已测量，不隐藏。
- **泛化**：在语料中从未出现的俄语技术文档（`PERFORMANCE_ROADMAP.ru.md`）
  上，专家 22.56 对主干 25.62——**未见文本上 −12.0%**。
- 此处去噪谷底落在 2%（主干 PPL 24——这个领域主干并不算弱），所以体积
  收益小（479 → 472 MB）；故事在质量。在弱领域（主干 PPL 70）同一配方
  剪枝 11% 并削掉四分之一困惑度——见下一节。

## 比原始模型更小——而且更好：DTG-MA 烘焙

技能最强的形态不是伴随主干，而是在一个领域里*取代*它。DTG-MA 配方
（USPTO 申请 19/452,464，法律背景见 [PATENTS.md](../PATENTS.md)）
在你的任务语料上训练 FFN 神经元的 L1 正则掩码，捕捉*去噪谷底*
（先剪掉噪声神经元会让模型先变好，然后才开始变差），用 FCD 对末尾几层
做精修，最后 `--defrag` 烘焙出一个独立文件——被剪掉的神经元物理上不存在，
既不存储也不计算（申请 19/452,464 的 claims 9/10）：

```sh
# 原生，一条命令（见上一节）：
cortiq skill bake backbone.cmf --files corpus1.txt corpus2.txt --output specialist.cmf

# 或原始 torch 配方（相同两阶段；在 CUDA 机器上有用）：
python3 converter/make_skill_l1fcd.py --model <hf_snapshot_dir>   --id ru --files corpus1.txt corpus2.txt --out skill-ru
cortiq convert --model <hf_snapshot_dir> --defrag skill-ru   --quant q8_2f --output ru-specialist.cmf
```

用本仓库的运行时在 Qwen3.5-0.8B 上端到端实测，评测集是配方从未见过的
留出俄语技术文档：

| | 体积 | PPL（俄语技术，留出） | 解码 |
|---|---:|---:|---:|
| 原始检查点（bf16） | 1.6 GB | — | — |
| CMF q8_2f 基线 | 733 MB | 13.97 | 86.0 tok/s |
| **ru 专家（掩码 11% + FCD，defrag）** | **705 MB** | **11.92（−14.7%）** | **89.7 tok/s** |

比原始 LLM 小 2.3 倍、在领域上更好、而且更快——一次烘焙全部拿到。配方
自己在其领域内留出集上的报告走得更远：掩码谷底 70.5 → 54.2 PPL
（剪枝 11%），FCD 后 −38.7%，在独立的未见过技术语料上 −19.4%。

两条来自实测的诚实规则：

- **烘焙在主干薄弱处最亮眼。** 俄语技术文本（主干 PPL 70）给出完整
  效果；同一配方用在主干本就擅长的领域（代码，PPL 8.7）反而*更差*。
  先测主干在该领域的 PPL。
- **去噪谷底真实且狭窄。** 训练过程中掩码的留出 PPL：0% 时 67.9 →
  **11% 时 54.2（谷底）** → 18% 时 77.1。配方会自动停在谷底；不要为了
  体积硬推过去。

`cortiq skill add --sparse <keep>` 提供掩码的*免训练*快速近似（按任务
激活质量做逐层 top-K）——适合探路，但诚实实测：8 条提示词的校准下
keep 0.5 时崩溃（PPL 59 对 11.9）。训练出的掩码才是真方法；这个参数
只是侦察兵。

## 缩小技能的磁盘占用

技能的成本应当等于微调实际改变的部分——没被碰过的神经元不值得占用字节。
两个参数控制这一点，都经过实测，都由 `--quality` 把关：

**`--min-delta <x>`——不存储微调没碰过的东西。** 每个候选张量都会经由
参考解码器与主干比较；相对变化低于阈值的张量被丢弃——运行时在那里读主干
条目，而供体里放的本来就是同样的东西。门控会打印完整的增量分布，先看清
再下刀：

```
# ru 供体，实测：
delta gate ≥ 0.0000001: kept 72 / dropped 0 unchanged tensor(s) (−0.0 MB);
rel-delta min 0.0980 / median 0.2196 / max 0.3724
```

请用主干的*量化噪声底*来校准阈值：用主干自己的源检查点做一次自体移植
（`--min-delta 0.0000001`），读打印出的中位数——那就是纯量化误差
（我们的 q8 主干实测中位数 0.92%；自体移植配 `--min-delta 0.02` 会正确
丢弃全部 72 个张量并拒绝烘焙）。这个量级的增量是噪声而非信号。三个演示
供体处处都在它之上（sql 0.9–2.6%、thinker 1.8–3.5%、ru 9.8–37%），所以
门控正确地全部保留——它在微调局部化时才有收益（只合并进几个投影的
LoRA、只动过深层的微调），而且从不撒谎：先测量，后裁剪。

**`--skill-quant <enc> [--mean-bits N]`——给叠加层用更便宜的编码。**
逐张量 dtype 是 CMF 的原生能力（规范 §3），技能可以比主干住得更省。
在 q8 主干上的 `ru` 技能实测（留出俄语散文，主干 PPL 11.88）：

| 编码 | 体积 | 技能 PPL | 结论 |
|---|---:|---:|---|
| q8（与主干相同） | 314 MB | 11.03（−7.1%） | 完整质量 |
| `--skill-quant vbit --mean-bits 6` | 257 MB（−18%） | 11.19（−5.8%） | 保住大部分收益 |
| `--skill-quant vbit`（4.25 位） | 184 MB（−41%） | 12.17（+2.5%） | **比主干还差** |
| `--skill-quant q4` | 176 MB（−44%） | 12.20（+2.7%） | **比主干还差** |

教训与量化一贯的教训相同，只是下沉了一层：*微调的信号*必须扛得住新增
的噪声。0.5B 的 SFT 增量（此处相对 10–37%）能撑过约 6 位，在 4 位时
淹没。缩小之后务必用 `--quality` 重测——无论结果如何，数字都会写进注册
表，文件自带裁决。

也可以手动限制层数（`--layers 12-23` 体积减半）；规则相同——验证你
关心的行为是否保留。

## 技能的"护照"——交接时要附带什么

注册表已经携带了诚实交换所需的几乎一切；如果你要发布技能（或为将来的
skill-hub 做准备），最小护照如下：

| 字段 | 来源 | 用途 |
|---|---|---|
| `id`、`name` | `skill add --id/--name` | 注册表身份 |
| 来源 | 供体仓库+修订号，或烘焙语料文件列表 | 可复现性 |
| 供体许可证 | HF 检查点的卡片 | 再分发权重差量的权利 |
| `quality` | `--quality held-out.txt`——写入注册表 | 实测结论：主干 → 叠加后，在什么上测 |
| `--min-delta` 阈值 | 烘焙命令 | 有多少张量被当作量化噪声丢弃 |
| 编码 | `--skill-quant`/`--mean-bits` | 读者可判断信号是否扛过压缩 |
| 路由提示词 | `--prompts file.txt` | φ 描述符：文件如何认出"自己的"提示词 |

除许可证和来源外，其余都随文件本身携带（`skill list` 可见）；这两项
请写在旁边的说明里。在同一主干的文件间搬移技能是目录操作——无需重算
权重。

## 冻结核心之上的任务（Embryo）

DTG-MA 烘焙替换几个 FFN。任务走得更远：它重新训练 token 经过的每一个投影，而基础模型毫无损失，因为路由器只把需要任务的
请求交给它，其余一切仍由基因组本身执行。

```bash
# 1. the task, trained from the genome's own checkpoint with the core frozen
cortiq-embryo sft --ckpt genome.ckpt --shard task-train.sft --val task-dev.sft \
  --train-only @proj --steps N --lr LR --out task.ckpt
# 2. packed over the genome: a proj_replace record + router v2 that reads the system turn
cortiq-embryo skill-bake --ckpt genome.ckpt --base genome.cmf --task-ckpt task.ckpt --id tools \
  --sft-train task-train.sft --sft-dev task-dev.sft --sft-final task-final.sft --sft-manifest task.manifest.json \
  --phi-prompts tools.prompts.jsonl --general-prompts general.prompts.jsonl \
  --phi-system-max 512 --phi-layer 7 --layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --out routed.cmf
# 3. the gate: prompts the task must not take stay on the backbone; then the record goes live
cortiq route-eval routed.cmf --prompts-jsonl general.jsonl --expect backbone --include-quarantine --json > gate.json
cortiq skill-gate routed.cmf --id tools --gate gate.json --status active
cortiq serve routed.cmf --port 8000
```

- `@proj` 是 `proj_replace` 记录可以携带的部分：GDN 的输入/输出投影、注意力的 q/k/v/o、共享 FFN 和专家。嵌入、归一化、
  卷积、衰减参数和输出头逐位保持不变；训练器在每次保存前核对它们，核心若有变动，`skill-bake` 拒绝该检查点。
- 文件的主干与基因组逐字节相同，因此困惑度、知识和指令遵循都与基因组一致。记录是按基因组编码存储的被改动张量：在
  `q8_2f` 基因组上，任务通道与其自身的 `q8_2f` 导出逐字节相同。
- 路由器读取系统轮（`--phi-system-max`）：客户端放在那里的工具列表决定请求的去向。为此，类别提示和 `route-eval` 的行带有
  `"system"`。`serve` 对 chat 和 completions 请求都这样路由。系统文本超过上限时，从 `<tools>` 块开始读取，因此代理自己的长文本
  不会遮住函数列表。
- 代理的训练记录：Hermes Agent 使用 `sft-prepare --format messages --seq 4608`（其系统轮为 3500–4100 个 token）。系统轮放不下的
  记录会被丢弃并计数。角色 `assistant_context` 只展示之前的回复（包括错误的调用），不作为训练目标。
- 长记录配短答案：`--replay-fifths 1 --replay-targets 256`。损失是一个批次内所有目标的平均值，一个 4608 token 的普通文本窗口
  会压过四个各约三十 token 的答案。
- 同一技能继续训练之后：`replace_skill`（`cortiq-core` 的示例）用新记录替换旧记录；基因组、路由器和其他技能逐字节不变。
- 记录以隔离状态写入。`skill-gate --status active` 配合已测量的 `route-eval` 摘要将其启用；之后 `serve` 不需要任何参数。

在 Embryo-340M 上的测量：已发布的 alpha 加上 "tools" 任务，模型卡评测框架（IFEval 用 Google 检查器、BFCL v4、R 集），
RTX 3060。所有 IFEval 提示和所有 R 集请求都留在主干上；它们的文本与 alpha 逐字节相同。

| Embryo-340M，模型卡评测框架 | alpha | alpha + 任务，经路由 |
|---|---|---|
| IFEval strict，提示 / 指令 | 25.32 / 36.45 | 25.32 / 36.45 |
| BFCL v4 micro | 33.67 | 35.05 |
| BFCL live simple | 23.64 | 26.36 |
| BFCL irrelevance | 35.83 | 43.33 |
| BFCL simple Python | 51.50 | 51.50 |
| BFCL multiple | 30.5 | 32.5 |
| BFCL parallel | 11.5 | 6.0 |
| R 集，362 个智能体任务 | 139 | 139 |
| 困惑度 | 21.94 | 21.94 |

速度：在 CUDA 与 Metal 常驻图上，φ 在图中计算，到其所在层即停止（`CMF_EMBRYO_PROBE=0`：主机计算）。在 CUDA 上，分块预填充
以 GEMM 运行被路由的专家（`CMF_EMBRYO_CUDA_MOE_GEMM=0`），GDN 递推每四个值列一个 warp（`CMF_EMBRYO_CUDA_GDN_WARP=0`）。在图不
接管 φ 的地方（CPU、wgpu），φ 走批量预填充（`CMF_PHI_BATCH=0`：逐位置）。

响应请求的通道接续路由器的探测。每条被路由的记录都位于 φ 所在层之上，因此探测在 φ 及以下各层的行与状态交给通道，通道只
预填充其上的各层（`CMF_PROBE_REUSE=0`：通道预填充整个堆栈）。在主机上状态被复制；在常驻图上，探测的设备序
列直接转交给通道。探测还会保留它对系统轮次的计算：下一个系统轮次相同的请求（智能体的工具列表、固定指令）只计算用户轮次；常驻
图保留该轮次中完整的 64 行分块（`CMF_PROBE_HEAD=0`：关闭）。贪心回复逐 token 相同。替换 φ 以
下层的记录（Embryo-340M 的 `tools` 记录替换全部 16 层）在探测之后仍需预填充整个堆栈。

## 底层原理

- 技能张量是名为 `skill.{id}.{tensor}` 的普通目录条目——像其它张量一样
  mmap，首次触碰时换页加载。存储按 |主干| + Σ|增量| 增长
  （[规范 §9](CMF_V2_SPEC.zh.md)）。
- 运行时通过来源间接层解析每个张量：主干条目或
  `skill.{active}.{name}`——是替换而非相加，从不组装完整的技能模型。
- 路由是仿射子空间上的 recon-argmin：没有训练过的门控、没有分类器——
  选择是*文件本身的属性*。`route`、`explain`、`--blend`、
  `--route-dynamic` 读取的都是同一份约 4 KB 的描述符。
- 注册表的 `quality` 字段是诚实契约（claim 16，[PATENTS.md](../PATENTS.md)）：测了什么、在什么上测、
  结果如何。`skill list` 会显示它。

## 烘焙一次，分享增量：独立技能文件

烘焙出的专家与基座的差别只是几十个张量加一份掩码目录。自 0.5.63 起，
这个差别可以作为独立的 `.cmf` 传播：

```bash
# 你（一次，用你的 GPU）：烘焙，然后裁出增量
cortiq skill bake base.cmf --files corpus/*.txt --steps-a 150 --steps-b 90 -o specialist.cmf
cortiq skill export specialist.cmf --base base.cmf --id gfx-html -o gfx.skill.cmf

# 任何人（几秒，无需 GPU）：附加到自己的基座副本上
cortiq skill apply base.cmf gfx.skill.cmf -o specialist.cmf
```

在 Nanbeige 4.2 图形专家上的实测：2.4 GB 的专家导出为 **557 MB** 的
技能文件，`apply` 精确复原（held-out PPL 到最后一位相同）。

技能文件通过注册表记录中的**身份键**绑定基座：`base_dir_hash` 是基座
张量目录的哈希——正是裁出增量所针对的那些字节——因此 `apply` 会拒绝
错误或重新量化过的基座，而不是悄悄产出嵌合体（懂行的人有 `--force`）。
技能文件升起 `SKILL_FILE` 特性位：旧读取器大声拒绝，运行时拒绝*运行*
它——半张网络不是模型——并提示先附加到基座。

对循环 Transformer，内部掩码是按访问的（`LOOP_MASKS`）：循环的两遍
携带独立掩码；正是它让循环主干变得可剪枝（共享掩码曾付出 ×32 PPL 的
代价——那次测量迫使我们引入这一区分）。
