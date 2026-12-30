# MiniCPM-o 5.5 in Cortiq

Use a **single multimodal CMF** built from [OpenBMB MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5).
The tokenizer, chat template, visual and audio encoders, projections, and speech model are in the
same file as the language model. For spoken answers choose a file that also includes Token2wav.
No model Python code, ONNX runtime, separate speech service or second model is needed at inference.

## Run

```sh
cortiq run mini-q4tp.cmf --image photo.jpg --prompt "What is on the table?"
cortiq run mini-q4tp.cmf --audio question.wav --prompt "Answer in English." --speech-out answer.wav
cortiq run mini-q4tp.cmf --video clip.mp4 --prompt "What changed from start to finish?"
cortiq serve mini-q4tp.cmf --host 127.0.0.1 --port 8080
```

Open the local server URL for chat with picture and audio attachments, or use the CLI.
Repeat or combine the media options. The CLI puts pictures, sampled video frames, audio clips,
then text into the user turn. Use the API for interleaved input. Media need a fresh local chat
prompt: no raw IDs, saved state, peer or split. Use mono WAV at 16 kHz to avoid resampling.
Video uses one frame per second, up to 64 frames. Y4M and frame directories work natively.
For other containers install ffmpeg and ffprobe. When present, the soundtrack is paired with
the sampled frames; a second audio argument is unnecessary.

### Live conversation

Start `cortiq serve` as above, open `http://localhost:8080`, then choose **Live conversation** in
chat. Start the microphone in the dialog. Add the camera only when you want it. Speak over the
response to interrupt it, or use the interrupt button. The live transcript and media are not
appended to saved chats. Closing the dialog ends the session and releases the devices.
Browsers require a secure context for the microphone. For a server on another machine, forward
its loopback port with `ssh -L 8080:127.0.0.1:8080 HOST` and open the same localhost URL, or
serve the UI and the WebSocket from the same HTTPS origin.

Live mode needs a CMF with the **causal** voice weights, a free local slot and matching GPU
prefill and decode graphs (or CPU execution). The session uses its own microphone, KV/GDN,
canvas, speech and vocoder state. An interrupt stops pending output but keeps the conversation.
Audio arrives in 100 ms packets; the model processes one second at a time, with at most one
camera frame per second. Vision runs independently, dropping superseded frames and giving
priority to pending voice synthesis. The microphone does not pause for synthesis or playback.
When available in the CUDA build, a single compatible Ampere-or-newer NVIDIA GPU with
at least 11 GiB total and 10 GiB free is preferred for this model; an explicit `CMF_GPU`
selection wins. On a slower device try a voice-only call before enabling the camera.
The session ends when the context fills or a bounded queue overflows, instead of dropping speech
or playing responses increasingly late. Availability of the protocol is not a throughput guarantee.

**Live protocol** (Cortiq extension, not the OpenAI Realtime API): connect to
`ws://localhost:8080/v1/realtime` and wait for a JSON `ready` event. Use binary little-endian
signed PCM16 mono at 16 kHz for input, 24 kHz for output. A binary message is raw samples, not WAV.
Optional camera messages are `{"type":"frame","data":"<base64 JPEG>"}` (max 1024×1024,
512 KiB message) and `{"type":"camera_off"}`. Frames are tagged with the one-based microphone
second being captured. The next complete second consumes the newest finished projection,
at most two seconds old. Each JSON `unit` event carries the one-based input second `seq`,
`camera_seq` (the incorporated frame's input second, or null when there is no new frame),
`epoch`, `speaking`, `p_speak`, `text` (delta) and `end_of_turn`. Audio follows asynchronously.
On barge-in, clear local playback, send `{"type":"interrupt"}`, and ignore old output until
`{"type":"interrupted","epoch":1}` (the epoch increments each time). Continue sending mic audio
during interruption. A JSON `error` ends the session. Close the socket to hang up.

**CLI and ordinary chat completions** return a complete reply. Use the live socket above for
continuous input. Spoken replies use the bundled reference voice and direct-answer mode.
Keep the answer short
enough to reach the end marker. The synthesis limit is 2,048 acoustic codes at 25 Hz.
No MTP head is inferred from the wrapper's config: the original weight index has none.

**Speech languages.** The [upstream model card](https://huggingface.co/openbmb/MiniCPM-o-5_5)
lists English and Chinese. Text generation and speech synthesis use separate decoders.
Correct text in another language does not imply intelligible audio: in tests, Russian
and Turkish replies had correct text but unreliable pronunciation. For these languages,
prefer text output. Changing the interface language does not change the speech decoder.

### Apple silicon

On Apple silicon, build the CLI with `--features gpu`. For a duplex CMF, `run` and `serve`
select **Metal through wgpu** unless `CMF_GPU` is set. This path keeps camera positions,
attention KV and the recurrent GDN state on the same backend when switching between
media batches and speech decisions. Forcing the native-only Metal backend does not
provide that combination. With a streamed Q4TP expert bank, short batches stage each
selected expert once instead of copying every expert in the layer. With 2–32 input
rows, experts already in the Metal pool are copied on-device. Only misses need
another read of the mapped model and a host upload.

For iOS, link [cortiq-ffi](../crates/cortiq-ffi/README.md#ios) and use
`cortiq_chat_media` for a bounded local turn, including optional 24 kHz speech.
This is not a continuous microphone session. The 22.74 GB Q4TP file still needs an
addressable file mapping, plus memory for the active weights, encoders, KV and scratch.
A successful arm64 build or Metal adapter check is **not** proof that the full file
fits an iPhone. Test memory pressure and latency on the target device before shipping.

Run the small decoder parity and expert-staging tests on a Mac with a Metal adapter:

```sh
CMF_GPU=wgpu cargo test -p cortiq-engine --features gpu --lib -- --ignored --test-threads=1 \
  minicpmo_metal_live_prefill_decode_parity omni_selected_matches_full_metal
```

To time the staging step alone, set `CMF_METAL_STAGE_BENCH=1` on that command.
This opt-in test uses a synthetic full-size Q4TP layer (2048 × 512), ten warm
experts and one miss. It alternates upload and reuse with identical synchronization.
It needs several GiB of free memory and does not measure end-to-end tokens/s.

### OpenAI-compatible API

POST to `/v1/chat/completions`. Use ordinary string content or an ordered array of
`text`, `image_url` (inline base64 data URL) and `input_audio` (base64 WAV) parts.
The MiniCPM-o server does not open arbitrary local paths or fetch remote URLs from a request.
Send a video as ordered images. Omit `modalities` and `audio` to receive text alone.

```json
{
  "model": "mini-q4tp",
  "messages": [{"role": "user", "content": "Say hello in one sentence."}],
  "modalities": ["text", "audio"],
  "audio": {"voice": "default", "format": "wav"},
  "stream": false,
  "max_tokens": 128
}
```

Read `choices[0].message.content` and base64-decode `choices[0].message.audio.data`
as a mono PCM16 WAV at 24 kHz. This route does not combine audio output with tools or SSE.

## Run a public CMF without a separate download step

`cortiq run hf://owner/repo --prompt "Hello"` and `cortiq serve hf://owner/repo` resolve a public
Hugging Face model repository. A single top-level base CMF wins, or a unique Q4TP among
multiple profiles. To select explicitly, pass `hf://owner/repo/file.cmf`. This does not
fetch shards, sidecars, model code or private models.

The CLI pins the download to the Hub commit and verifies size and SHA-256 before installing it
in `~/.cache/cortiq/models/<sha256>/`. A repeated Hub request checks the metadata and cached file.
For offline use pass the cached local path. Local paths do not trigger Hub lookups.

## Build a CMF (publishers only)

Use the unmodified upstream model directory with the original safetensors index, shards,
tokenizer, template and processor settings. The separate speech decoder assets are not
included in the source index. To enable WAV output, prepare their safe representation **once**
before conversion. Use Python 3.12 with matching CPU PyTorch and torchaudio, plus
`numpy safetensors soundfile onnxruntime s3tokenizer librosa`. The packer verifies the
published SHA-256 of each required asset for revision
`360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be` and loads only weights. It stores the default
voice features and float32 flow, offline HiFT and causal HiFT tensors in `assets/token2wav.safetensors`.

```sh
python scripts/minicpmo/package_voice.py ./MiniCPM-o-5_5
cortiq convert --model ./MiniCPM-o-5_5 --quant q4tp --output mini-q4tp.cmf \
  --also-output q8_2f=mini-q8_2f.cmf
cortiq verify mini-q4tp.cmf
cortiq verify mini-q8_2f.cmf
```

The compact profile uses Q4TP expert matrices and eight-bit embedding, classifier and attention
weights. The larger profile keeps the experts at eight bits too. Both preserve the sensitive
controls, the non-language matrices and convolutions at higher precision. A conversion without
the prepared asset keeps media input but cannot return a WAV.

For developer parity tests, `scripts/minicpmo/{audio,vision}_reference.py` read the original
shards with PyTorch CPU (vision also needs Pillow 13). Their headers give the opt-in Rust test
commands. The `reference_voice_roundtrip` test takes `CMF_MINICPMO_VOICE` pointing to the
prepared asset and runs the actual Conformer, flow and HiFT independently of the LLM.

### Test live mode

On an otherwise idle test server bound to 127.0.0.1:18155, run the following from the source
tree with Python 3, `numpy soundfile websockets>=13 pillow`. Supply two distinct spoken questions,
the first asking for a long reply. The test streams recorded input at wall-clock speed, sends an interrupt
160 ms after the first detected voice onset, and saves a new directory with local-only audio and timings.
For the camera run the screen is red before the interruption and blue afterwards.

```sh
python scripts/minicpmo/live_check.py count-to-thirty.wav capital-of-japan.wav check-audio
python scripts/minicpmo/live_check.py count-to-thirty.wav what-colour.wav check-camera --camera
```

Inspect `report.json` and listen to `before.wav` and `after.wav`: transport timing alone cannot
prove speech intelligibility, comprehension of a new question, or camera grounding.
`scripts/minicpmo/*reference.py` also document the separate PyTorch parity checks.


A separate browser test exercises the real chat screen, playback clock, AudioWorklet
barge-in detector, camera encoder and socket together. Use a dedicated local test server,
Playwright and Chromium. The test passes synthetic WAV questions and canvas video through
virtual MediaStreams; it does not request physical camera or microphone access. The second
question should ask about the camera colour. No interrupt button or protocol message is
injected. Check the saved audio and transcript in addition to the timing assertions.

```sh
python scripts/minicpmo/live_browser.py count-to-thirty.wav what-colour.wav check-browser
```
