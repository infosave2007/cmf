#!/usr/bin/env python3
"""Independent CPU reference for MiniCPM-o 5.5 offline audio embeddings.

    python3 audio_reference.py src ap-ref [--wav mono16k.wav] [--threads 8]
    python3 audio_reference.py src ap-batch-ref --batch-max-samples 26881
    CMF_GPU=0 CMF_MINICPMO_MODEL=/path/full.cmf CMF_MINICPMO_AUDIO_REF=/path/ap-ref \
      cargo test --release --locked -p cortiq-engine --lib minicpmo_audio::tests::ap_reference \
      -- --ignored --nocapture --test-threads=1

Only torch and safetensors are needed. No downloads or model Python code.
Read only the namespaced audio tensors, on CPU in float32, from the original
BF16 shards. Default input: deterministic noise and silence across two chunks.
The optional batch fixture also encodes the same clip with the mel padding
of a longer companion, using the full published attention mask. Only the
companion's length matters; separate batch items have no shared activations.
Source contract: openbmb/MiniCPM-o-5_5 @ 360ce87c, MiniCPMAAudioProcessor
and MiniCPMO.get_audio_embedding with audio_chunk_length=1.0.
"""
import argparse
import array
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import random
import re
import sys
import wave


SR = 16_000
BLOCK = SR * 30
HOP = 160
FFT = 400


def inputs(src):
    cfg = json.loads((src / "config.json").read_text())
    ap = cfg["audio_config"]
    if (cfg["model_type"], cfg["audio_pool_step"], cfg["audio_chunk_length"], cfg["hidden_size"],
            ap["num_mel_bins"], ap["encoder_layers"], ap["encoder_attention_heads"], ap["d_model"],
            ap["encoder_ffn_dim"], ap["max_source_positions"]) != (
            "minicpmo", 5, 1, 2048, 80, 24, 16, 1024, 4096, 1500):
        raise ValueError("not the expected MiniCPM-o 5.5 audio geometry")
    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {k: v for k, v in idx.items() if k.startswith(("apm.", "audio_projection_layer."))}
    if len(tensors) != 371 or not all(
            re.fullmatch(r"model-\d{5}-of-00016\.safetensors", v) for v in tensors.values()):
        raise ValueError("unexpected audio tensor index")
    return tensors


def samples(path):
    if path is None:
        rng = random.Random(55)
        return [rng.randint(-4000, 4000) / 32768 if (i // 2600) % 3 else 0.0
                for i in range(20_401)]
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, SR, 2):
            raise ValueError("use mono PCM16 WAV at 16000 Hz")
        if not 1281 <= f.getnframes() <= 2 * BLOCK:
            raise ValueError("reference clip must contain 1281 samples to 60 seconds")
        pcm = array.array("h", f.readframes(f.getnframes()))
        if len(pcm) != f.getnframes():
            raise ValueError("truncated WAV")
    if sys.byteorder != "little":
        pcm.byteswap()
    return [v / 32768 for v in pcm]


def frontend(torch, pcm):
    # Slaney's 80 area-normalised mel triangles over 201 one-sided FFT bins.
    m = torch.linspace(0, 15 + 27 * math.log(8) / math.log(6.4), 82, dtype=torch.float64)
    hz = torch.where(m < 15, m * 200 / 3, 1000 * (6.4 ** ((m - 15) / 27)))
    delta = hz.diff()
    ramp = hz[:, None] - torch.linspace(0, 8000, 201, dtype=torch.float64)
    filters = torch.minimum(-ramp[:-2] / delta[:-1, None], ramp[2:] / delta[1:, None])
    filters = filters.clamp_min(0) * (2 / (hz[2:] - hz[:-2]))[:, None]
    signal = torch.nn.functional.pad(pcm, (0, BLOCK - len(pcm)))
    fft = torch.stft(signal, n_fft=FFT, hop_length=HOP, window=torch.hann_window(FFT),
                     center=True, pad_mode="reflect", return_complex=True)
    mel = (filters.float() @ fft[:, :-1].abs().square()).clamp_min(1e-10).log10()
    mel = (torch.maximum(mel, mel.max() - 8) + 4) / 4
    return mel[:, :(len(pcm) + HOP - 1) // HOP]


def encode_segment(torch, get, mel, padded_frames):
    F = torch.nn.functional
    valid = mel.shape[1]
    x = F.pad(mel, (0, padded_frames - valid)).unsqueeze(0)
    for stride in (1, 2):
        name = f"apm.conv{stride}"
        x = F.gelu(F.conv1d(x, get(name + ".weight"), get(name + ".bias"), stride=stride, padding=1))
    x = x[0].T
    n = x.shape[0]
    x = x + get("apm.embed_positions.weight")[:n]
    idx = torch.arange(n)
    # Reproduce the published padding comparison against mel length (not
    # downsampled length) and the one-second bidirectional chunk mask.
    masked = (idx[None, :] >= valid) | (idx[None, :] // 50 > idx[:, None] // 50)

    def norm(t, name):
        return F.layer_norm(t, (1024,), get(name + ".weight"), get(name + ".bias"), eps=1e-5)

    def linear(t, name):
        b = None if name.endswith(".k_proj") else get(name + ".bias")
        return F.linear(t, get(name + ".weight"), b)

    for layer in range(24):
        p = f"apm.layers.{layer}"
        a = norm(x, p + ".self_attn_layer_norm")
        q, k, v = [linear(a, f"{p}.self_attn.{s}_proj").reshape(n, 16, 64).transpose(0, 1)
                   for s in ("q", "k", "v")]
        score = (q * (64 ** -0.5)) @ k.transpose(-1, -2)
        score.masked_fill_(masked, float("-inf"))
        ctx = (score.softmax(-1) @ v).transpose(0, 1).reshape(n, 1024)
        del score
        x = x + linear(ctx, p + ".self_attn.out_proj")
        x = x + linear(F.gelu(linear(norm(x, p + ".final_layer_norm"), p + ".fc1")), p + ".fc2")
    y = norm(x, "apm.layer_norm")
    y = F.relu(linear(y, "audio_projection_layer.linear1"))
    y = linear(y, "audio_projection_layer.linear2")
    rows = F.avg_pool1d(y.T.unsqueeze(0), 5, stride=5)[0].T
    return rows[: ((valid + 1) // 2) // 5]


def write_f32(path, tensor):
    data = array.array("f", tensor.flatten().tolist())
    if sys.byteorder != "little":
        data.byteswap()
    with path.open("xb") as f:
        data.tofile(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--batch-max-samples", type=int,
                        help="also test padding to the longest clip in a prompt, in 16 kHz samples")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="check config, index and PCM without loading weights")
    args = parser.parse_args()
    idx = inputs(args.src)
    pcm = samples(args.wav)
    preview = dict(samples=len(pcm), frames=math.ceil(len(pcm) / HOP),
                   tokens=math.ceil(len(pcm) / (2 * HOP)) // 5, shards=dict(Counter(idx.values())))
    if args.batch_max_samples is not None:
        if args.batch_max_samples < len(pcm):
            parser.error("--batch-max-samples must cover the entire input clip")
        preview.update(batch_max_samples=args.batch_max_samples,
                       batch_frames=math.ceil(min(args.batch_max_samples, BLOCK) / HOP))
    if args.dry_run:
        print(json.dumps(preview))
        return
    if args.out.exists():
        parser.error("output directory must not already exist")
    import torch
    from safetensors import safe_open
    torch.set_num_threads(args.threads)
    with torch.inference_mode(), ExitStack() as stack:
        handles = {shard: stack.enter_context(safe_open(str(args.src / shard), framework="pt", device="cpu"))
                   for shard in sorted(set(idx.values()))}
        used = set()

        def get(key):
            used.add(key)
            return handles[idx[key]].get_tensor(key).float()

        raw = torch.tensor(pcm, dtype=torch.float32, device="cpu")
        mels = [frontend(torch, segment) for segment in raw.split(BLOCK)]
        max_frames = max(m.shape[1] for m in mels)
        embeddings = torch.cat([encode_segment(torch, get, m, max_frames) for m in mels])
        if used != idx.keys():
            raise RuntimeError(f"unused AP tensors: {idx.keys() - used}")
        if tuple(embeddings.shape) != (preview["tokens"], 2048) or not embeddings.isfinite().all():
            raise RuntimeError(f"unexpected reference output: {embeddings.shape}")
        batch = None
        if args.batch_max_samples is not None:
            batch = torch.cat([encode_segment(torch, get, m, preview["batch_frames"]) for m in mels])
            if batch.shape != embeddings.shape or not batch.isfinite().all():
                raise RuntimeError(f"unexpected padded reference output: {batch.shape}")
        args.out.mkdir(parents=True)
        write_f32(args.out / "pcm.f32", raw)
        write_f32(args.out / "mel.f32", torch.cat(mels, dim=1).T)
        write_f32(args.out / "embeddings.f32", embeddings)
        if batch is not None:
            write_f32(args.out / "batch_embeddings.f32", batch)
        meta = dict(preview, torch=torch.__version__, tensors=len(used), embedding_width=2048,
                    input=args.wav.name if args.wav else "synthetic noise/silence, seed 55")
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps(meta))


if __name__ == "__main__":
    main()
