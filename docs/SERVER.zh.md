# 服务器：网页界面、API 与应用连接

`cortiq serve` 为一个模型提供 OpenAI 兼容的 HTTP API，并在同一端口上提供网页界面。

```bash
cortiq serve model.cmf --port 8080 --host 127.0.0.1
```

端口打开后，控制台会显示可以在浏览器中打开的地址和需要填写的设置：

```
==================================================================================
CORTIQ ADDRESSES - open in a browser:
  Web interface, dashboard and chat:  http://127.0.0.1:8080/
  API request monitor:                http://127.0.0.1:8080/api-monitor
  Models and their Model ID (JSON):   http://127.0.0.1:8080/v1/models
  Server state (JSON):                http://127.0.0.1:8080/health
----------------------------------------------------------------------------------
HARNESS / ZCODE SETTINGS:
  Base URL:           http://127.0.0.1:8080/v1
  API format:         Chat completions (/chat/completions)
  API key:            local (any text: this server does not check it)
  Model ID:           lfm2.5-2.6b-q4tp
  Context window:     32768 (the model allows 131072: set CMF_MAX_SEQ to raise it)
  Max output tokens:  8192 (recommended)
  The client sets the reply limit; a request without one gets 8192 tokens.
  The limit is bounded by the free context: leave room for the request,
  the history and the model's reasoning.
==================================================================================
```

所有数值都来自正在运行的服务器：上下文窗口是本次启动所允许的大小，推荐的回复上限是它的四分之一，最多 32 768。

## 网页界面

支持英文、俄文和中文：默认使用浏览器的语言，可在顶栏切换，所选语言会保留到下次访问。页面不从其他网站加载任何内容，
因此可以离线使用。

| 页面 | 显示内容 |
|---|---|
| `/`、`/dashboard` | 回答速度和读取提示词的速度、请求、显存、最近 30 次回答的速度、模型信息 |
| `/chat` | 与模型对话：流式输出，思考过程与回答分开显示，可附加文本文件提问，支持视觉的模型还可附加图片（回形针按钮、拖放或粘贴），显示对话占用的上下文，可保存为文件；模型旁边有生成模型文件时，还能生成图片、3D 模型、语音、音乐、视频并转写语音：[见下文](#聊天中的图片3d语音音乐和视频) |
| `/test` | 在本机测试模型：写作速度、读取最长 64 000 token 文本的速度、十道有标准答案的题、日常任务的等待时间；可保存结果图片，并保留最近十次测试 |
| `/settings` | 模型、指示与采样、上下文窗口、设备和内存，详见下文 |
| `/api-monitor` | 最近 200 个请求：客户端、结果、token 数、速度、首个 token 用时、错误 |
| `/connect` | 带复制按钮的应用设置、连接检查，以及 curl、PowerShell、Python 和 JavaScript 示例 |

### PCIe 链路与流量

`/dashboard` 和 `/api-monitor` 显示每张显卡的实时数据，单卡也能查看。PCIe 读数不会保存到请求历史中。
空闲时显卡可能会降低 PCIe 链路速率以节能，请在生成回答时检查链路。如果预期为 `x16`，但负载下仍为 `x1` 或 `x4`，
请检查插槽和设备间的通道分配。

在 `GET /health` 和 `GET /v1/cortiq/overview` 的响应中，`device.cards[].pcie` 对象及其各字段均为可选项：

- `gen` / `max_gen`：当前和最高 PCIe 代际；`width` / `max_width`：当前和最大通道数。
  Linux 上优先采用 sysfs 报告的显卡自身上限。NVML 报告的是显卡和系统共同支持的上限。
- `rx_kb_s` / `tx_kb_s`：从 GPU 的角度看，**所有进程**合计的接收和发送速率，单位为 KB/s。
  NVML 的采样窗口为 20 毫秒。这不是单次请求的平均值，也不是以 GT/s 表示的链路速率或理论带宽上限。

在 Linux 和 Windows 上，Cortiq 通过 NVIDIA NVML 获取 CUDA 设备和已知 PCI 地址的 Vulkan 设备的数据。
Linux 还可以通过 sysfs 读取链路参数，但不能读取流量。Apple Silicon 使用统一内存
（`device.cards[].unified_memory = true`），不适用 PCIe 指标。

## 聊天中的图片、3D、语音、音乐和视频

点击输入框上方的 *+*，选择模型，然后点击 **下载并安装**。服务器会自行从 Hugging Face 下载（不需要终端、其他程序或账号）并立即
接入，无需重启。窗口中显示已下载的大小、速度和剩余时间。关闭页面或重启服务器后下载会继续；*停止* 会保留已下载的部分，*继续*
从该处接着下载。下载前检查磁盘空间，下载后校验文件的 SHA-256。*删除* 会从磁盘移除已安装的模型，用它生成的结果会保留。

文件保存在聊天模型所在的文件夹，或 `--media` 中第一个可写的文件夹。只能在运行服务器的电脑上安装模型；如需允许网络中的其他电脑
安装，请用 `--allow-settings` 启动。`HF_ENDPOINT` 指定 Hugging Face 镜像，`HTTPS_PROXY` 指定代理。

放入该文件夹的自有生成模型文件也会自动出现。输入框上方的模式有：*聊天*、*图片*、*3D 模型*、*语音*、*音乐*、*视频*、*放大*、
*语音转文字*；只显示有对应文件的模式。

| 模式 | 提供 | 得到 | 文件 |
|---|---|---|---|
| 图片 | 文字描述；部分模型还接受参考图片 | PNG，一次一到四张 | Z-Image、Qwen-Image、Lumina-Image、Ideogram 以及 `cortiq imagine` 支持的其他模型 |
| 3D 模型 | 单个物体的图片 | 可在页面中旋转的模型，可下载 PLY | FLiTo |
| 语音 | 文字；部分模型还需要要模仿的声音录音 | WAV | Qwen3-TTS、OmniVoice、VoXtream3（需安装 espeak-ng）、Drama 3、Phonon、LFM3-Audio |
| 音乐 | 风格和情绪，可加歌词（用 `[verse]`、`[chorus]` 标出段落，未标注的歌词按主歌处理） | WAV | MiniMax-Music |
| 视频 | 文字描述，部分模型可加起始图片或录音 | `PATH` 中有 `ffmpeg` 时为 MP4，否则为 AVI；页面都能播放 | LTX-2.5、MiniMax-H3、Kandinsky |
| 放大 | 小图或模糊的图片 | 更大的 PNG，可对比前后 | Kandinsky-ImageSR、SeedVR2 |
| 语音转文字 | 录音、视频或麦克风 | 文字和带时间的 SRT | Whisper、GigaAM、TinyASR、Nemotron Transcribe、LFM3-Audio |

- 每个模式只显示该文件真正支持的选项，不常用的收在 *更多选项* 中。留空表示使用模型的默认值。
- 生成 3D 时，页面会自动把物体从背景中抠出，并在开始前给您看结果：可以画框，再涂抹要保留或去除的部分。背景透明的图片直接使用。
- 结果可以一键进入下一步：图片生成 3D、生成视频、放大，或交给能看图的模型。
- 有语音识别模型时，聊天会出现麦克风：说的话会变成消息文字。有语音模型时，每个回答都有 *朗读* 按钮。浏览器只允许本机
  （`localhost`）或 https 页面使用麦克风。
- 会调用工具的聊天模型在对话中被要求时可自行生成（“画一只猫”）。开关在聊天设置中；参数少于 20 亿的模型默认关闭。
- 任务逐个执行，每个任务都在独立进程中运行，因此生成模型只在工作时占用内存。聊天模型保持加载：如果两者无法同时放进显卡，任务会失败并
  说明原因。请选择更小的尺寸或更小的生成模型，或缩短聊天模型的上下文。
- 期间可以关闭或刷新页面：任务会继续，结果不会丢失。

没有聊天模型时，`cortiq serve FLiTo-1step-f16.cmf` 会为该生成模型单独打开同一页面：它的模式，以及设置中的模型、设备、内存和线程。
那里没有模型测试、自动调优、API 监控和应用连接，因为没有模型用文字回答。

| 参数 | 作用 |
|---|---|
| `--media 文件或文件夹` | 其他位置的生成模型，或存放它们的文件夹；可多次使用 |
| `--media-dir 文件夹` | 结果的保存位置，会一直保留。不加此参数时结果在用户的缓存文件夹中，7 天后删除 |

## 设置

每一项从一开始就有自己的取值，只需修改想要改变的部分。同样的内容有两种设置方式，可以同时使用。

**在页面** `/settings` 上：

- *回答* 从下一个请求起生效，无需重启：指示、思考、温度、top-p、top-k、重复惩罚、回复上限。适用于所有没有自带取值的聊天和程序。
- *引擎* 会用新的取值重启服务器并重新加载模型：上下文窗口、同时回答数、设备、显存、草稿、长文本紧凑内存、处理器线程、技能。
  地址和进程号不变。如果模型无法以这些取值启动，会恢复之前的取值，并在页面上说明原因。
- *模型* 启动同一文件夹中的另一个文件。

- *自动调优* 会替您找出其中最快的设置，详见下文。

页面会以命令行的形式显示同样的启动方式，并带有复制按钮。取值按模型分别保存，下次启动时自动恢复：
`~/.config/cortiq/serve.json`，Windows 上为 `%APPDATA%\cortiq\serve.json`。

### 自动调优

`/settings` 上的 *寻找最佳设置* 按钮会开始搜索。模型提出要修改什么，引擎以该设置启动并测速，下一个建议再以已有的数据为依据。

1. 选择最看重的方面：快速回答、长文本与智能体，或多人同时使用。
2. 如有要求，用自己的话写下来（例如“上下文至少 32 000，显卡最多使用 20 GB，不要更改设备”）。上下文和人数也可以在单独的字段中设置。
3. 可以查看 *给模型的任务*：处理器、内存、显卡、模型、当前设置以及可以修改的内容。这段文字可以复制给其他模型；把它的回答粘贴到
   要求中，它的方案会最先被测量。
4. 点击开始。每个方案都会重新启动服务器，写两段文字，阅读一段藏有事实的文本，并检查是否找到该事实。其他程序在此期间需要等待。

结束时运行的是测量过两次的最佳方案，旁边列出其他值得选择的方案：书写最快、阅读最快、上下文更大、占用更少。
**在您点击 *保留* 之前不会保存任何内容**；*恢复原样* 会恢复之前的设置。

- 建议既来自模型，也来自引擎自带的列表，因此即使模型太小或太慢、无法给出建议，搜索也能进行。
- 不会影响速度的设置不会尝试：当整个模型都在显卡上时，线程数和更小的上下文就是如此。
- 回答速度取自一段对话和一份 JSON 数据，使用服务器自身的温度，与用户实际得到的一致。温度为 0 时数字会更高，但意义更小：草稿更容易猜中这样的文本。
- 每次启动后的首次回答不计入测量。对于大模型或首次使用的设备，它可能需要几分钟。如果此后仍有部分模型从磁盘读入内存，调优也会等待其完成。
- 无法启动的方案同样是一种结果：搜索会从之前的设置继续。
- 与当前设置相差不到 5 % 的方案不值得更换。如果当前设置能答对而某个方案答错，则该方案绝不会被选用。
- 只有在您允许时，才会关闭图像功能或使用长文本紧凑内存。
- 搜索在服务器中进行，可以关闭页面。*停止* 会恢复之前的设置。
- 不支持拆分在多台电脑上的模型（`--peer`）。

**在命令行中**，与以前一样：参数和 `CMF_*` 变量。命令行给出的取值优先于页面保存的取值，页面会将其显示为固定值。

| 参数 | 作用 |
|---|---|
| `--no-saved` | 启动时不使用页面保存的取值 |
| `--allow-settings` | 允许网络中的其他电脑修改设置、安装和删除模型；不加此参数时只能在本机修改 |

## 连接应用

ZCode、Cline、Open WebUI 以及任何支持 OpenAI 兼容地址的程序都需要相同的几项：从控制台的方框或 `/connect` 页面复制即可。
服务器接受任意模型名称和任意密钥。

请在应用中设置回复上限（Max output tokens，`max_tokens`）：未设置时使用模型文件自带的上限；
文件中没有时取上下文的四分之一，最多 32 768 个 token。

## 智能体：Responses API

`POST /v1/responses` 是 OpenAI 面向智能体的 API：模型请求调用你程序中的函数，服务器记住每一步，下一个请求只需指明上一个回答，
不必重新发送整个对话。智能体框架或 OpenAI 官方客户端只需要地址 `http://127.0.0.1:8080/v1`（端口即 `--port` 指定的端口）和任意密钥。

```bash
curl http://127.0.0.1:8080/v1/responses -H "Content-Type: application/json" -d '{
  "model": "cmf", "input": "解释哈希表的工作原理。", "max_output_tokens": 1024
}'
```

带一个函数的完整智能体（`pip install openai`）：

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")

def get_weather(city):
    return {"city": city, "temperature_c": -7, "sky": "snow"}

tools = [{
    "type": "function", "name": "get_weather", "description": "The weather in a city now.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}]
ask = dict(model="cmf", tools=tools, max_output_tokens=2048)

r = client.responses.create(input="What should I wear in Kazan today? Look the weather up first.", **ask)
while calls := [item for item in r.output if item.type == "function_call"]:
    results = [{"type": "function_call_output", "call_id": c.call_id,
                "output": json.dumps(get_weather(**json.loads(c.arguments)))} for c in calls]
    r = client.responses.create(previous_response_id=r.id, input=results, **ask)
print(r.output_text)
```

- `stream=True` 边生成边发送事件；`conversation` 以 id 在服务器上保存对话；`background=True` 立即返回，回答完成后通过
  `GET /v1/responses/{id}` 获取。
- 对于可读取图片的模型，图片是一个 `input_image` 部分。
- `tools` 只接受函数。OpenAI 的托管工具（`web_search`、`code_interpreter` 等）会返回 400：本机没有可以执行它们的程序。
- 不设置 `max_output_tokens` 时，上限与聊天 API 相同：上下文的四分之一，最多 32 768 个 token。

## HTTP API

| 地址 | 作用 |
|---|---|
| `POST /v1/chat/completions` | 一轮对话；`stream: true` 会边生成边发送 |
| `POST /v1/completions` | 续写 `prompt` |
| `POST /v1/responses` | 同一推理流程上的 OpenAI Responses API：`stream`、`background`、`previous_response_id`、`conversation`、工具、`text.format`、`input_image` |
| `GET` / `DELETE /v1/responses/{id}`、`GET /v1/responses/{id}/input_items`、`POST /v1/responses/{id}/cancel`、`POST /v1/responses/input_tokens` | 已保存的回答、它的输入、停止后台回答、统计请求的 token 数 |
| `POST /v1/conversations`、`GET` / `DELETE /v1/conversations/{id}`、`GET /v1/conversations/{id}/items` | 用于 `conversation` 续接的对话 |
| `GET /v1/models` | 模型、上下文窗口和推荐的回复上限 |
| `GET /health` | 状态：模型、设备、运行时间、正在处理的请求 |
| `GET /healthz` | 服务器运行时返回 200 |
| `GET /props` | llama-server 客户端所需的信息：上下文窗口、槽位数、对话模板 |
| `GET /v1/cortiq/overview` | 概览页面的数据 |
| `GET /v1/cortiq/requests` | API 监控的数据 |
| `GET /v1/cortiq/settings` | 设置、可选项、文件夹中的模型 |
| `POST /v1/cortiq/settings` | 新的回答设置：`{"temperature": 0.3, "system": "..."}`；省略的字段使用模型自己的取值 |
| `POST /v1/cortiq/restart` | 以 `{"engine": {"context": 8192}}` 或 `{"model": "other.cmf"}` 启动 |
| `GET /v1/cortiq/tuning` | 自动调优：电脑信息、已测量的方案、最佳方案 |
| `POST /v1/cortiq/tuning` | 开始：`{"goal": "chat", "trials": 8, "wishes": "..."}`；`goal` 为 `chat`、`long` 或 `many`；另有 `context`、`people`、`allow: ["vision", "attention"]` |
| `POST /v1/cortiq/tuning/prompt` | 以同样的请求体返回给模型的任务，不启动搜索 |
| `POST /v1/cortiq/tuning/stop`、`POST /v1/cortiq/tuning/apply` | 恢复之前的设置；保留方案 `{"trial": 3}`（0 为之前的设置） |
| `GET /v1/cortiq/media` | 这里可以生成什么：生成模型文件、各自接受的输入和选项、正在运行的任务 |
| `POST /v1/cortiq/media/jobs` | 生成：`{"maker": "z-image-turbo.cmf", "kind": "picture", "prompt": "a red fox", "options": {"size": "1024x1024"}}`；`images` 和 `audio` 接受 `data:` 地址，或之前任务的文件 `{"job": "...", "file": "picture.png"}` |
| `GET /v1/cortiq/media/jobs/{id}`、`POST /v1/cortiq/media/jobs/{id}/cancel` | 任务进度和文件；停止任务 |
| `GET /v1/cortiq/media/files/{id}/{name}` | 结果文件；支持 `Range` |
| `GET /v1/cortiq/media/shelf` | 可安装的模型及各自状态：`absent`、`waiting`、`running`、`checking`、`stopped`、`failed`（原因在 `fault` 中）、`have` |
| `POST /v1/cortiq/media/shelf/{file}/install`、`.../stop`、`.../discard`、`.../remove` | 下载并安装，或继续下载；停止并保留已下载的部分；停止并删除已下载的部分；删除已安装的模型（有任务正在使用时返回 409） |
| `GET /v1/cortiq/status` | 引擎状态；会等待当前回答结束 |

访问未知地址会返回 404，并指出可能的正确地址：如果客户端的地址缺少 `/v1`，会直接提示。

监控只保存指标，从不保存请求和回答的文本。这些数据保存在内存中，服务器停止后即消失。

Responses API 会保存文本，用于 `previous_response_id` 和 `conversation`：已保存的回答（连同输入，包括以 `data:` URL
发送的图片）和对话保存在内存中，最多最近 1 024 个回答和 256 个对话，每类不超过 128 MiB（`CMF_RESPONSES_STORE_MB=N`
设为 N MiB）；最旧的先被移除。`store: false` 的回答不会保存（`background` 回答总会保存，`conversation` 仍会记录这一轮）。
服务器停止后即消失。

## 在后台运行

服务器本身没有后台模式：由 shell 启动它，使其在终端关闭后继续运行。在 macOS 和 Linux 上：

```bash
(trap '' HUP; exec cortiq serve model.cmf --port 8080) > cortiq.log 2>&1 < /dev/null &
```

在 macOS 上，如果由脚本、代理或 SSH 会话启动，`nohup` 可能以 `can't detach from console` 结束；上面的命令不需要 `nohup`。
也可以使用 `screen -dmS cortiq cortiq serve model.cmf --port 8080`，再用 `screen -r cortiq` 查看控制台。

模型加载完成后端口才会打开，大文件需要一些时间。请等待端口打开，而不是等待固定的时间；如果端口没有打开，请查看
`cortiq.log`：

```bash
until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 2; done; echo ready
```

## 谁可以访问

`--host` 默认为 `0.0.0.0`：网络中的任何设备都能打开页面、聊天和监控，服务器也不校验密钥。使用 `--host 127.0.0.1`
则只能在本机访问。除非启动时加了 `--allow-settings`，否则设置只能在本机修改。

## 其他类型的模型

生成模型文件（图片、3D、语音、音乐、视频、放大、转写）会[单独为它打开页面](#聊天中的图片3d语音音乐和视频)。
GigaAM 和 TinyASR 还响应 `POST /v1/audio/transcriptions`。嵌入或决策文件会启动各自类型的服务器。它们打印同样的方框，列出自己的地址和请求格式，但没有聊天页面。
启用密钥的决策服务器只列出无需密钥即可打开的地址。
