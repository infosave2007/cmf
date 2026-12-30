#!/usr/bin/env python3
"""CPU fixture for MiniCPM-o 5.5 live microphone units, no model code.

    python3 scripts/minicpmo/stream_audio_reference.py src mic-ref [--units 31]
    CMF_GPU=0 CMF_MINICPMO_MODEL=/path/full.cmf CMF_MINICPMO_STREAM_AUDIO_REF=mic-ref \
      cargo test --release --locked -p cortiq-engine --lib minicpmo_audio::tests::stream_reference \
      -- --ignored --nocapture --test-threads=1

Uses only torch and safetensors. The default six units exercise the log-floor
switch; use 31 for the sliding mel window and the independent Whisper KV reset.
Follows OpenBMB 360ce87c: utils.encode_audio_streaming, StreamingMelProcessorExact,
MiniCPMO.get_audio_embedding_streaming and MiniCPMWhisperEncoder.forward.
"""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import json
import math
from pathlib import Path
import random

from audio_reference import FFT, HOP, SR, inputs, samples, write_f32


def recording(wav, units):
    if wav:
        if units is not None:
            raise ValueError("use either --wav or --units")
        data = samples(wav)
        if len(data) <= SR:
            raise ValueError("use more than one second of microphone audio")
        data.extend([0.0] * (-len(data) % SR))
        return data
    rng = random.Random(55)
    data = []
    for unit in range(units or 6):
        amp = [350, 4000, 1100, 0, 400, 300][unit % 6]
        data.extend(rng.randint(-amp, amp) / 32768 if (i // 2600) % 3 else 0.0
                    for i in range(SR))
        data[-1] = 0.05
    return data


def filters(torch):
    # Slaney: 80 area-normalised mel triangles over 201 one-sided FFT bins.
    m = torch.linspace(0, 15 + 27 * math.log(8) / math.log(6.4), 82, dtype=torch.float64)
    hz = torch.where(m < 15, m * 200 / 3, 1000 * (6.4 ** ((m - 15) / 27)))
    delta = hz.diff()
    ramp = hz[:, None] - torch.linspace(0, 8000, 201, dtype=torch.float64)
    bank = torch.minimum(-ramp[:-2] / delta[:-1, None], ramp[2:] / delta[1:, None])
    return (bank.clamp_min(0) * (2 / (hz[2:] - hz[:-2]))[:, None]).float()


def mel_units(torch, pcm):
    bank = filters(torch)
    pending = torch.empty(0)
    window = torch.empty(0)
    last_emitted = base = 0
    for i, unit in enumerate(pcm.split(SR)):
        pending = torch.cat([pending, unit])
        if i == 0:
            pending = torch.nn.functional.pad(pending, (16560 - len(pending), 0))
        need = 16480 if i == 0 else SR
        window = torch.cat([window, pending[:need]])
        pending = pending[need:]
        if len(window) >= 30 * SR:
            window = window[10 * SR:]
            base += 10 * SR // HOP
        # Deliberately recompute the entire window, not Rust's cached peaks.
        spectrum = torch.stft(window, n_fft=FFT, hop_length=HOP, window=torch.hann_window(FFT),
                              center=True, pad_mode="reflect", return_complex=True)
        power = (bank @ spectrum[:, :-1].abs().square()).clamp_min(1e-10).log10()
        if len(window) >= 5 * SR:
            power = torch.maximum(power, power.max() - 8)
        stable = min(power.size(1), (len(window) - FFT // 2) // HOP + 1)
        start = max(0, last_emitted - 2) - base
        last_emitted += 100
        end = last_emitted + 2 - base
        assert start >= 0 and end <= stable and end - start == (102 if i == 0 else 104)
        yield (power[:, start:end] + 4) / 4


def encode_unit(torch, get, mel, kv):
    F = torch.nn.functional

    def norm(x, name):
        return F.layer_norm(x, (1024,), get(name + ".weight"), get(name + ".bias"), eps=1e-5)

    def linear(x, name):
        bias = None if name.endswith(".k_proj") else get(name + ".bias")
        return F.linear(x, get(name + ".weight"), bias)

    x = mel.unsqueeze(0)
    for stride in (1, 2):
        p = f"apm.conv{stride}"
        x = F.gelu(F.conv1d(x, get(p + ".weight"), get(p + ".bias"), stride=stride, padding=1))
    positions = get("apm.embed_positions.weight")
    if kv and kv[0][0].size(1) + x.size(2) >= positions.size(0):
        kv.clear()
    past = kv[0][0].size(1) if kv else 0
    # Remove the real CNN overlap even on a cache reset.
    left = 0 if mel.size(1) == 102 else 1
    x = x[0, :, left:-1].T
    assert x.shape == (50, 1024)
    x = x + positions[past:past + len(x)]
    for i in range(24):
        p = f"apm.layers.{i}"
        a = norm(x, p + ".self_attn_layer_norm")
        q, k, v = [linear(a, f"{p}.self_attn.{s}_proj").reshape(len(x), 16, 64).transpose(0, 1)
                   for s in ("q", "k", "v")]
        if i in kv:
            k = torch.cat([kv[i][0], k], dim=1)
            v = torch.cat([kv[i][1], v], dim=1)
        kv[i] = k, v
        score = (q * (64 ** -0.5)) @ k.transpose(-1, -2)
        ctx = (score.softmax(-1) @ v).transpose(0, 1).reshape(len(x), 1024)
        x = x + linear(ctx, p + ".self_attn.out_proj")
        x = x + linear(F.gelu(linear(norm(x, p + ".final_layer_norm"), p + ".fc1")), p + ".fc2")
    y = F.relu(linear(norm(x, "apm.layer_norm"), "audio_projection_layer.linear1"))
    y = linear(y, "audio_projection_layer.linear2")
    return F.avg_pool1d(y.T.unsqueeze(0), 5, stride=5)[0].T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--units", type=int, choices=range(2, 61), metavar="2..60")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="check config, tensor index and input only")
    args = parser.parse_args()
    index = inputs(args.src)
    data = recording(args.wav, args.units)
    units = len(data) // SR
    meta = dict(units=units, samples=len(data), tokens=units * 10, tensors=len(index))
    if args.dry_run:
        print(json.dumps(meta))
        return
    if args.out.exists():
        parser.error("output directory must not already exist")
    import torch
    from safetensors import safe_open
    torch.set_num_threads(args.threads)
    with torch.inference_mode(), ExitStack() as stack:
        handles = {name: stack.enter_context(safe_open(str(args.src / name), framework="pt", device="cpu"))
                   for name in sorted(set(index.values()))}

        @lru_cache(maxsize=None)
        def get(key):
            return handles[index[key]].get_tensor(key).float()

        pcm = torch.tensor(data, dtype=torch.float32, device="cpu")
        mel = list(mel_units(torch, pcm))
        kv = {}
        rows = torch.cat([encode_unit(torch, get, unit, kv) for unit in mel])
        if get.cache_info().currsize != len(index):
            raise RuntimeError("unused AP weights")
        if rows.shape != (units * 10, 2048) or not rows.isfinite().all():
            raise RuntimeError(f"invalid streaming reference output: {rows.shape}")
        args.out.mkdir(parents=True)
        write_f32(args.out / "pcm.f32", pcm)
        write_f32(args.out / "mel.f32", torch.cat(mel, dim=1).T)
        write_f32(args.out / "embeddings.f32", rows)
        meta.update(torch=torch.__version__, input=args.wav.name if args.wav else "synthetic, seed 55")
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps(meta))


if __name__ == "__main__":
    main()
