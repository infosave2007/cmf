#!/usr/bin/env python3
"""Independent PyTorch CPU reference for streaming MiniCPM-o Conformer.

    python3 scripts/minicpmo/stream_conformer_reference.py src/assets/token2wav.safetensors conf-ref
    CMF_GPU=0 CMF_MINICPMO_MODEL=/path/full.cmf CMF_MINICPMO_CONFORMER_REF=conf-ref \
      cargo test --release --locked -p cortiq-engine --lib conformer_reference \
      -- --ignored --nocapture --test-threads=1

No model Python imports, checkpoint execution or network access. Uses the
original StepAudio2 packed cache layout and literal ESPnet rel_shift from
UpsampleConformerEncoderV2.forward_chunk, plus Token2wav._trim_conformer_cache.
"""
import argparse
import math
from pathlib import Path

from audio_reference import write_f32


CHUNKS = (7, 25, 25, 25, 3)


def generate(torch, tensors, out):
    F = torch.nn.functional

    def get(key):
        return tensors.get_tensor("token2wav.flow." + key)

    def linear(x, name):
        bias = None if name.endswith(".linear_pos") else get(name + ".bias")
        return F.linear(x, get(name + ".weight"), bias)

    def norm(x, name, eps=1e-5):
        return F.layer_norm(x, (512,), get(name + ".weight"), get(name + ".bias"), eps)

    def embed(x, name):
        return norm(linear(x, name + ".out.0"), name + ".out.1") * math.sqrt(512)

    def conv(x, name):
        return F.conv1d(x, get(name + ".weight"), get(name + ".bias"))

    def stack(x, history, name):
        rows = x.size(1)
        keys = rows + (history[0].size(2) if history[0] is not None else 0)
        angle = torch.arange(keys - 1, -keys, -1, dtype=torch.float32)[:, None] * torch.exp(
            torch.arange(0, 512, 2) * -(math.log(10000.0) / 512))
        pe = torch.stack([angle.sin(), angle.cos()], dim=-1).reshape(1, 2 * keys - 1, 512)
        updated = []
        for i, cached in enumerate(history):
            p = f"{name}.{i}"
            att = p + ".self_attn"
            h = norm(x, p + ".norm_mha", 1e-12)
            q, k, v = [linear(h, f"{att}.linear_{s}").view(1, rows, 8, 64).transpose(1, 2)
                       for s in ("q", "k", "v")]
            if cached is not None:
                old_k, old_v = cached.chunk(2, dim=-1)
                k = torch.cat([old_k, k], dim=2)
                v = torch.cat([old_v, v], dim=2)
            updated.append(torch.cat([k, v], dim=-1))
            rel = linear(pe, att + ".linear_pos").view(1, -1, 8, 64).transpose(1, 2)
            ac = (q + get(att + ".pos_bias_u")[:, None, :]) @ k.transpose(-2, -1)
            bd = (q + get(att + ".pos_bias_v")[:, None, :]) @ rel.transpose(-2, -1)
            if ac.shape != bd.shape:
                padded = F.pad(bd, (1, 0)).view(1, 8, 2 * keys, rows)
                bd = padded[:, :, 1:].reshape_as(bd)[..., :keys]
            context = (((ac + bd) / 8).softmax(-1) @ v).transpose(1, 2).reshape(1, rows, 512)
            x = x + linear(context, att + ".linear_out")
            h = linear(norm(x, p + ".norm_ff", 1e-12), p + ".feed_forward.w_1")
            x = x + linear(F.silu(h), p + ".feed_forward.w_2")
        return x, torch.stack(updated)

    prompt = tensors.get_tensor("token2wav.voice.codes").long().flatten()
    speaker = tensors.get_tensor("token2wav.voice.speaker").reshape(1, 192)
    projected = linear(F.normalize(speaker, dim=1), "spk_embed_affine_layer")
    cnn = torch.zeros((1, 512, 6))
    packed = None

    def chunk(ids, last=False):
        nonlocal cnn, packed
        x = embed(F.embedding(ids[None], get("input_embedding.weight")), "encoder.embed")
        if last:
            x = F.pad(x, (0, 0, 0, 3))
        a = F.leaky_relu(conv(x.transpose(1, 2), "encoder.pre_lookahead_layer.conv1"))
        b = conv(torch.cat([cnn[:, :, :2], a], dim=2), "encoder.pre_lookahead_layer.conv2")
        x = x[:, :-3] + b.transpose(1, 2)
        old = [None] * 6 if packed is None else packed[:6, :, :, :packed.size(3) // 2]
        x, first = stack(x, old, "encoder.encoders")
        up = F.interpolate(x.transpose(1, 2), scale_factor=2.0, mode="nearest")
        up = torch.cat([cnn[:, :, 2:], up], dim=2)
        cnn = torch.cat([a[:, :, -2:], up[:, :, -4:]], dim=2)
        x = embed(conv(up, "encoder.up_layer.conv").transpose(1, 2), "encoder.up_embed")
        x, second = stack(x, [None] * 4 if packed is None else packed[6:], "encoder.up_encoders")
        packed = torch.cat([first.repeat(1, 1, 1, 2, 1), second])
        if packed.size(3) > 2 * len(prompt) + 100:
            tokens = packed[:6, :, :, :packed.size(3) // 2]
            tokens = torch.cat([tokens[:, :, :, :len(prompt)], tokens[:, :, :, -50:]], dim=3)
            mels = torch.cat([packed[6:, :, :, :2 * len(prompt)], packed[6:, :, :, -100:]], dim=3)
            packed = torch.cat([tokens.repeat(1, 1, 1, 2, 1), mels])
        return linear(norm(x, "encoder.after_norm"), "encoder_proj")[0]

    ids = (torch.arange(sum(CHUNKS)) * 613 + 51) % 6561
    ids[:3] = 4218
    results = {"speaker": projected, "codes": ids, "prompt": chunk(torch.cat([prompt, prompt[:3]]))}
    offset = 0
    for i, length in enumerate(CHUNKS):
        end = offset + length
        results[f"chunk{i}"] = chunk(ids[offset:end + 3], last=end == len(ids))
        assert results[f"chunk{i}"].shape == (2 * length, 80)
        offset = end
    if not all(torch.isfinite(t).all() for t in results.values()):
        raise ValueError("non-finite reference")
    out.mkdir(parents=True)
    for key, tensor in results.items():
        write_f32(out / f"{key}.f32", tensor.float())
    print({key: list(t.shape) for key, t in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory must not already exist")
    import torch
    from safetensors import safe_open
    torch.set_num_threads(args.threads)
    with torch.inference_mode(), safe_open(str(args.weights), framework="pt", device="cpu") as tensors:
        generate(torch, tensors, args.out)
