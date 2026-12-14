# The server: web interface, API, connecting an app

`cortiq serve` puts one model behind an OpenAI-compatible HTTP API, with a web interface on the same port.

```bash
cortiq serve model.cmf --port 8080 --host 127.0.0.1
```

When the port is open, the console shows what to open and what to enter:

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

Every value is the running server's: the context window is the one this start allows, and the recommended reply limit is
a quarter of it, 32 768 at most.

## Web interface

English, Russian and Chinese: the language comes from the browser, the selector in the top bar changes it, and the choice
is kept for the next visit. The page loads nothing from other sites, so it works offline.

| page | what it shows |
|---|---|
| `/` | the speed of the answer and of reading the prompt, requests, memory of the card, the speed of the last 30 answers, the model's facts |
| `/chat` | a conversation with the model: streamed, the reasoning apart from the answer, instructions, temperature and reply limit in Settings |
| `/api-monitor` | the last 200 requests: client, result, tokens, speed, time to the first token, errors |
| `/connect` | the settings for an app with Copy buttons, a check of the connection, examples for curl, PowerShell, Python and JavaScript |

## Connecting an app

ZCode, Cline, Open WebUI and any other program that takes an OpenAI-compatible address ask for the same fields: copy them
from the block or from `/connect`. The server answers to any model name and any key.

Set the app's reply limit (Max output tokens, `max_tokens`): a request without one is cut at 256 tokens.

## HTTP API

| endpoint | what it does |
|---|---|
| `POST /v1/chat/completions` | a chat turn; `stream: true` sends the answer as it is decoded |
| `POST /v1/completions` | the continuation of a `prompt` |
| `GET /v1/models` | the model, its context window and the recommended reply limit |
| `GET /health` | the state: model, device, uptime, requests running now |
| `GET /healthz` | 200 while the server is up |
| `GET /v1/cortiq/overview` | what the overview page shows |
| `GET /v1/cortiq/requests` | what the API monitor shows |
| `GET /v1/cortiq/status` | the engine's state; waits for a running answer |

An unknown address gets a 404 that names the likely one: a client whose base URL lacks `/v1` is told so.

The monitor keeps figures, never the texts of requests or answers. They live in memory until the server stops.

## Who can reach it

The default `--host` is `0.0.0.0`: every device of the network can open the page, the chat and the monitor, and the
server checks no key. `--host 127.0.0.1` keeps it on this computer.

## Other kinds of models

A speech, embedding or decision file starts a server of its own kind. It prints the same block with its own addresses and
request format; it has no chat page. A decision server with keys lists only the addresses that open without one.
