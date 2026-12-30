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

Repeat or combine the media options. The CLI puts pictures, sampled video frames, audio clips,
then text into the user turn. Use the API for interleaved input. Media need a fresh local chat
prompt: no raw IDs, saved state, peer or split. Use mono WAV at 16 kHz to avoid resampling.
Video uses the existing Cortiq frame sampler (1 frame/s, up to 32 frames). Y4M and frame
directories work natively; other containers use ffmpeg and ffprobe. To include the soundtrack
supply a separate audio clip.

**Scope:** request/reply chat, not continuous listening, real-time interruption or full duplex.
Spoken replies use the bundled reference voice and direct-answer mode. Keep the answer short
enough to reach the end marker. The synthesis limit is 2,048 acoustic codes at 25 Hz.
No MTP head is inferred from the wrapper's config: the original weight index has none.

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
as a mono PCM16 WAV at 24 kHz. Audio output does not accept tools or streaming.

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
voice features and float32 flow and HiFT tensors in `assets/token2wav.safetensors`.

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
shards with PyTorch CPU (vision also needs Pillow). Their headers give the opt-in Rust test
commands. The `reference_voice_roundtrip` test takes `CMF_MINICPMO_VOICE` pointing to the
prepared asset and runs the actual Conformer, flow and HiFT independently of the LLM.
