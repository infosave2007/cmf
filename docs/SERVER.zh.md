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
  The client sets the reply limit; a request without one gets 256 tokens.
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
| `/` | 回答速度和读取提示词的速度、请求、显存、最近 30 次回答的速度、模型信息 |
| `/chat` | 与模型对话：流式输出，思考过程与回答分开显示，可在设置中填写指示、温度和回复上限 |
| `/api-monitor` | 最近 200 个请求：客户端、结果、token 数、速度、首个 token 用时、错误 |
| `/connect` | 带复制按钮的应用设置、连接检查，以及 curl、PowerShell、Python 和 JavaScript 示例 |

## 连接应用

ZCode、Cline、Open WebUI 以及任何支持 OpenAI 兼容地址的程序都需要相同的几项：从控制台的方框或 `/connect` 页面复制即可。
服务器接受任意模型名称和任意密钥。

请在应用中设置回复上限（Max output tokens，`max_tokens`）：未设置时，回答会在 256 个 token 处截断。

## HTTP API

| 地址 | 作用 |
|---|---|
| `POST /v1/chat/completions` | 一轮对话；`stream: true` 会边生成边发送 |
| `POST /v1/completions` | 续写 `prompt` |
| `GET /v1/models` | 模型、上下文窗口和推荐的回复上限 |
| `GET /health` | 状态：模型、设备、运行时间、正在处理的请求 |
| `GET /healthz` | 服务器运行时返回 200 |
| `GET /v1/cortiq/overview` | 概览页面的数据 |
| `GET /v1/cortiq/requests` | API 监控的数据 |
| `GET /v1/cortiq/status` | 引擎状态；会等待当前回答结束 |

访问未知地址会返回 404，并指出可能的正确地址：如果客户端的地址缺少 `/v1`，会直接提示。

监控只保存指标，从不保存请求和回答的文本。这些数据保存在内存中，服务器停止后即消失。

## 谁可以访问

`--host` 默认为 `0.0.0.0`：网络中的任何设备都能打开页面、聊天和监控，服务器也不校验密钥。使用 `--host 127.0.0.1`
则只能在本机访问。

## 其他类型的模型

语音、嵌入或决策文件会启动各自类型的服务器。它们打印同样的方框，列出自己的地址和请求格式，但没有聊天页面。
启用密钥的决策服务器只列出无需密钥即可打开的地址。
