#!/usr/bin/env python3
"""CPU float32 fixture for the native MiniCPM-o 5.5 streaming flow decoder.

    python scripts/minicpmo/stream_flow_reference.py src/assets/token2wav.safetensors flow-ref
    CMF_GPU=0 CMF_MINICPMO_MODEL="$PWD/full.cmf" CMF_MINICPMO_STREAM_FLOW_REF="$PWD/flow-ref" \
      cargo test --release --locked -p cortiq-engine --lib minicpmo_flow::stream::tests::reference \
        -- --ignored --nocapture --test-threads=1

Only PyTorch and safetensors. No model Python, downloads or pickle. Synthetic
Conformer outputs isolate the estimator from the encoder and vocoder. Chunks
3 and 4 exercise trimming and reuse of a trimmed (not cumulative) noise offset.
"""

import argparse
import array
import math
from pathlib import Path
import sys

from safetensors import safe_open
import torch
import torch.nn.functional as F


def save(path, value):
    if not torch.isfinite(value).all():
        raise ValueError(f"nonfinite tensor: {path}")
    data = array.array("f", value.flatten().tolist())
    if sys.byteorder != "little":
        data.byteswap()
    path.write_bytes(data.tobytes())


class Estimator:
    def __init__(self, weights, prompt_frames):
        self.weights = weights
        self.prompt_frames = prompt_frames
        self.memory = {}
        self.noise = torch.randn(1, 80, 1000)

    def affine(self, key, x):
        return F.linear(x, self.weights[key + ".weight"], self.weights[key + ".bias"])

    def norm(self, key, x):
        return F.layer_norm(
            x, (x.shape[-1],), self.weights[key + ".weight"], self.weights[key + ".bias"]
        )

    @staticmethod
    def adapt(x, shift, scale):
        return F.layer_norm(x, (512,), eps=1e-6) * (1 + scale) + shift

    def conv(self, key, x, left):
        x = x.transpose(1, 2)
        window = F.pad(x, (2, 0)) if left is None else torch.cat((left, x), dim=2)
        y = F.conv1d(window, self.weights[key + ".weight"], self.weights[key + ".bias"])
        return y.transpose(1, 2), window[:, :, -2:].clone()

    def block(self, step, layer, x, time):
        prefix = f"blocks.{layer}."
        old = self.memory.get((step, layer))
        a = self.affine(prefix + "adaLN_modulation.1", time).chunk(9, dim=-1)
        h = self.adapt(x, a[0], a[1])

        def heads(name):
            y = self.affine(prefix + "attn.to_" + name, h)
            return y.reshape(2, -1, 8, 64).transpose(1, 2)

        q = self.norm(prefix + "attn.q_norm", heads("q"))
        k = self.norm(prefix + "attn.k_norm", heads("k"))
        v = heads("v")
        if old is not None:
            k = torch.cat((k, old[0]), dim=2)
            v = torch.cat((v, old[1]), dim=2)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + a[2] * self.affine(prefix + "attn.proj", attn.transpose(1, 2).reshape_as(x))

        h = self.adapt(x, a[6], a[7])
        h, c1 = self.conv(prefix + "conv.block.1", h, old[2] if old else None)
        h = F.mish(self.norm(prefix + "conv.block.3", h))
        h, c2 = self.conv(prefix + "conv.block.6", h, old[3] if old else None)
        self.memory[step, layer] = k, v, c1, c2
        x = x + a[8] * h
        h = self.affine(prefix + "mlp.fc1", self.adapt(x, a[3], a[4]))
        return x + a[5] * self.affine(prefix + "mlp.fc2", F.gelu(h, approximate="tanh"))

    def chunk(self, mu, speaker, condition):
        offset = self.memory[0, 0][0].shape[2] if self.memory else 0
        length = mu.shape[0]
        x = self.noise[:, :, offset:offset + length].transpose(1, 2)
        cond = torch.cat((mu, speaker.expand(length, -1), condition), dim=-1)
        cond = torch.stack((cond, torch.zeros_like(cond)))
        schedule = 1 - torch.cos(torch.linspace(0, 1, 11) * 0.5 * torch.pi)
        omega = torch.exp(-math.log(10000) * torch.arange(128) / 128)
        for step, (t, dt) in enumerate(zip(schedule, schedule.diff())):
            phase = (1000 * t) * omega
            freq = torch.cat((phase.cos(), phase.sin())).expand(2, 1, -1)
            time = F.silu(self.affine("t_embedder.mlp.0", freq))
            time = F.silu(self.affine("t_embedder.mlp.2", time))
            y = self.affine("in_proj", torch.cat((x.expand(2, -1, -1), cond), dim=-1))
            for layer in range(16):
                y = self.block(step, layer, y, time)
            shift, scale = self.affine("final_layer.adaLN_modulation.1", time).chunk(2, dim=-1)
            vel = self.affine("final_layer.linear", self.adapt(y, shift, scale))
            x = x + dt * (1.7 * vel[:1] - 0.7 * vel[1:])

        if offset + length > self.prompt_frames + 100:
            def trim(tensor):
                return torch.cat((tensor[:, :, :self.prompt_frames], tensor[:, :, -100:]), dim=2)

            for key, (k, v, c1, c2) in self.memory.items():
                self.memory[key] = trim(k), trim(v), c1, c2
        print(f"offset={offset} frames={length} mean={x.mean().item():.6f}", flush=True)
        return x[0]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(553)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    prefix = "token2wav.flow.decoder.estimator."
    with safe_open(str(args.assets), framework="pt", device="cpu") as tensors:
        weights = {k[len(prefix):]: tensors.get_tensor(k) for k in tensors.keys() if k.startswith(prefix)}
        voice = tensors.get_tensor("token2wav.voice.speaker").reshape(1, 192)
        speaker = F.linear(
            F.normalize(voice, dim=1),
            tensors.get_tensor("token2wav.flow.spk_embed_affine_layer.weight"),
            tensors.get_tensor("token2wav.flow.spk_embed_affine_layer.bias"),
        )
        prompt = tensors.get_tensor("token2wav.voice.mel").reshape(-1, 80)[:12]
    estimator = Estimator(weights, len(prompt))
    prompt_mu = torch.randn_like(prompt)
    save(out / "speaker.f32", speaker)
    save(out / "prompt.f32", prompt)
    save(out / "prompt_mu.f32", prompt_mu)
    save(out / "noise.f32", estimator.noise.transpose(1, 2))
    estimator.chunk(prompt_mu, speaker, prompt)
    for i, length in enumerate((36, 50, 22, 20)):
        mu = torch.randn(length, 80)
        save(out / f"mu{i}.f32", mu)
        mel = estimator.chunk(mu, speaker, torch.zeros_like(mu))
        save(out / f"mel{i}.f32", mel)


if __name__ == "__main__":
    main()
