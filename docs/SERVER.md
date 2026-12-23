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
  The client sets the reply limit; a request without one gets 8192 tokens.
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
| `/chat` | a conversation with the model: streamed, the reasoning apart from the answer, text files and, for a model that sees, pictures to ask about (the clip button, drag and drop, paste), how much of the context the talk takes, Save as a file |
| `/test` | a test of the model on this computer: the speed of writing and of reading texts up to 64 000 tokens, ten tasks with known answers, the wait in everyday jobs; a picture to share and the history of the last ten runs |
| `/settings` | the model, its instructions and sampling, the context window, the device and memory: see below |
| `/api-monitor` | the last 200 requests: client, result, tokens, speed, time to the first token, errors |
| `/connect` | the settings for an app with Copy buttons, a check of the connection, examples for curl, PowerShell, Python and JavaScript |

## Settings

Everything has a value of its own from the start: settings are only for what you want to be different. There are two ways
to set the same things, and they work together.

**On the page** `/settings`:

- *Answers* apply to the next request without a restart: instructions, thinking, temperature, top-p, top-k, repetition
  penalty, reply limit. They hold for every chat and app that does not send a value of its own.
- *Engine* restarts the server with the new values and loads the model again: context window, answers at a time, device,
  device memory, drafts, compact memory for long texts, processor threads, skill. The address and the process number
  stay. If the model does not start with them, the values before come back, and the page says why.
- *Model* starts another file of the same folder.

- *Auto-tune* finds the fastest of these settings for you: see below.

The page shows the same start as a command line, with a Copy button. Values are kept for each model and come back with the
next start: `~/.config/cortiq/serve.json`, on Windows `%APPDATA%\cortiq\serve.json`.

### Auto-tune

The button *Find the best settings* on `/settings` starts a search. The model suggests what to change, the engine starts
with it and measures, and the next suggestion is based on the figures so far.

1. Choose what matters: quick answers, long texts and agents, or several people at once.
2. Write your wishes in your own words, if you have any ("a context of at least 32 000, at most 20 GB of the card, leave
   the device alone"). The context and the number of people can be set in their own fields too.
3. Look at *What the model is told*, if you like: the processor, the memory, the cards, the model, the settings of now and
   what can be changed. The text can be copied for another model; paste its answer into the wishes, and its variants are
   measured first.
4. Start. For every variant the server starts again, writes two texts, reads one with a fact hidden in it and checks that
   the fact was found. Other programs wait meanwhile.

At the end the best variant runs, measured twice, beside the others worth a choice: writes fastest, reads fastest, more
context, less memory. **Nothing is saved until you press *Keep it***; *Put it back* returns the settings of before.

- Suggestions come from the model and from the engine's own list, so the search also works with a model that is too small or
  too slow to suggest anything.
- What cannot change the speed is not tried: the threads and a smaller context while the whole model is on the card.
- The answer speed is that of a talk and of JSON data, written with the server's own temperature, as people get them. A
  figure taken at temperature 0 would be higher and mean less: drafts foresee such a text more easily.
- The first answer of a start is not counted. On a large model, or on a device used for the first time, it takes minutes.
  Where a part of the model is still read from the disk into memory after it, the search waits for that too.
- A variant that does not start is a result like any other: the search goes on from the settings before it.
- A variant within 5 % of the settings of now is no reason to change them. One that answers wrongly where the settings of now
  answer rightly is never chosen.
- Pictures are switched off and the compact memory for long texts is used only where you allow it.
- The search runs in the server: the page may be closed. *Stop* brings the settings of before back.
- It does not run for a model split between computers (`--peer`).

**On the command line**, as before: flags and `CMF_*` variables. What is given there is stronger than what the page has
saved, and the page shows it as fixed.

| flag | what it does |
|---|---|
| `--no-saved` | starts without the values saved on the page |
| `--allow-settings` | lets other computers of the network change the settings; without it only this computer can |

## Connecting an app

ZCode, Cline, Open WebUI and any other program that takes an OpenAI-compatible address ask for the same fields: copy them
from the block or from `/connect`. The server answers to any model name and any key.

Set the app's reply limit (Max output tokens, `max_tokens`): a request without one gets the file's own limit, or
a quarter of the context, at most 32 768 tokens.

## Agents: the Responses API

`POST /v1/responses` is OpenAI's API for agents: the model asks for functions of your program, the server remembers the
steps, and the next request names the previous one instead of sending the whole conversation again. An agent framework or
OpenAI's own client needs only the address `http://127.0.0.1:8080/v1` (the port is the one given to `--port`) and any key.

```bash
curl http://127.0.0.1:8080/v1/responses -H "Content-Type: application/json" -d '{
  "model": "cmf", "input": "Explain how a hash map works.", "max_output_tokens": 1024
}'
```

A complete agent with one function (`pip install openai`):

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

- `stream=True` sends the events as the answer is decoded; `conversation` keeps a dialogue on the server by its id;
  `background=True` returns at once, and `GET /v1/responses/{id}` gives the answer when it is ready.
- A picture is an `input_image` part, for a model that reads pictures.
- `tools` takes functions only. OpenAI's hosted tools (`web_search`, `code_interpreter` and others) get a 400: there is
  nothing on this computer to run them.
- Without `max_output_tokens` an answer gets the same limit as in the chat API: a quarter of the context, at most
  32 768 tokens.

## HTTP API

| endpoint | what it does |
|---|---|
| `POST /v1/chat/completions` | a chat turn; `stream: true` sends the answer as it is decoded |
| `POST /v1/completions` | the continuation of a `prompt` |
| `POST /v1/responses` | OpenAI's Responses API on the same pipeline: `stream`, `background`, `previous_response_id`, `conversation`, tools, `text.format`, `input_image` |
| `GET` / `DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items`, `POST /v1/responses/{id}/cancel`, `POST /v1/responses/input_tokens` | a stored response, its input, stopping a background one, counting a request's tokens |
| `POST /v1/conversations`, `GET` / `DELETE /v1/conversations/{id}`, `GET /v1/conversations/{id}/items` | conversations for `conversation` chaining |
| `GET /v1/models` | the model, its context window and the recommended reply limit |
| `GET /health` | the state: model, device, uptime, requests running now |
| `GET /healthz` | 200 while the server is up |
| `GET /v1/cortiq/overview` | what the overview page shows |
| `GET /v1/cortiq/requests` | what the API monitor shows |
| `GET /v1/cortiq/settings` | the settings, what can be chosen, the models of the folder |
| `POST /v1/cortiq/settings` | new answer settings: `{"temperature": 0.3, "system": "..."}`; a missing field is the model's own value |
| `POST /v1/cortiq/restart` | a start with `{"engine": {"context": 8192}}` or `{"model": "other.cmf"}` |
| `GET /v1/cortiq/tuning` | the auto-tune: the computer, the variants measured so far, the best one |
| `POST /v1/cortiq/tuning` | start it: `{"goal": "chat", "trials": 8, "wishes": "..."}`; `goal` is `chat`, `long` or `many`; also `context`, `people`, `allow: ["vision", "attention"]` |
| `POST /v1/cortiq/tuning/prompt` | the model's task for the same body, without a start |
| `POST /v1/cortiq/tuning/stop`, `POST /v1/cortiq/tuning/apply` | bring the settings of before back; keep variant `{"trial": 3}` (0: the settings of before) |
| `GET /v1/cortiq/status` | the engine's state; waits for a running answer |

An unknown address gets a 404 that names the likely one: a client whose base URL lacks `/v1` is told so.

The monitor keeps figures, never the texts of requests or answers. They live in memory until the server stops.

The Responses API does keep texts, for `previous_response_id` and `conversation`: stored responses (with their input,
pictures sent as `data:` URLs included) and conversations live in memory, the newest 1 024 responses and 256
conversations, each kind within 128 MiB (`CMF_RESPONSES_STORE_MB=N` sets N MiB); the oldest leave first. A response
with `store: false` is not kept (a `background` one always is, and a `conversation` still gets its turns). They are
gone when the server stops.

## Running in the background

The server has no background mode of its own: the shell starts it so that it outlives the terminal. On macOS and Linux:

```bash
(trap '' HUP; exec cortiq serve model.cmf --port 8080) > cortiq.log 2>&1 < /dev/null &
```

On macOS, `nohup` may stop with `can't detach from console` when a script, an agent or an SSH session starts it; the line
above does without `nohup`. `screen -dmS cortiq cortiq serve model.cmf --port 8080` works too, and `screen -r cortiq` shows
the console.

The port opens once the model is loaded, which takes a while for a large file. Wait for it rather than for a fixed time,
and look in `cortiq.log` if it does not come:

```bash
until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 2; done; echo ready
```

## Who can reach it

The default `--host` is `0.0.0.0`: every device of the network can open the page, the chat and the monitor, and the
server checks no key. `--host 127.0.0.1` keeps it on this computer. Settings are changed from this computer only, unless the
server was started with `--allow-settings`.

## Other kinds of models

A speech, embedding or decision file starts a server of its own kind. It prints the same block with its own addresses and
request format; it has no chat page. A decision server with keys lists only the addresses that open without one.
