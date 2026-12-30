#!/usr/bin/env python3
"""MiniCPM-o 5.5 streaming HiFT: independent CPU reference for native caches.

    python3 scripts/minicpmo/causal_hift_reference.py /path/to/HF-root /tmp/hift-ref
    CMF_GPU=0 CMF_MINICPMO_MODEL=/path/full.cmf CMF_MINICPMO_HIFT_REF=/tmp/hift-ref \
      cargo test --release --locked -p cortiq-engine --lib causal_hift_reference \
      -- --ignored --nocapture --test-threads=1

Read only the pinned hift.pt with weights_only=True, no repository imports.
Use the packaged reference speaker's mel when available, or --mel (LE f32,
[frames,80]); otherwise use deterministic synthetic features. The reference
implements the finite-history OpenBMB minicpmo-utils 2.0.7 BoundedVocoder,
not the native decoder's per-layer caches.
"""
import argparse
import array
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

SHA256 = "70997e384cb034fa9a33c875f357e4f3809defb46116fabed8ae31d57e9a02ec"
SIZES = (6, 2, 1, 7, 50, 3, 25)
HOP, SEED = 480, 55


def write(path, tensor):
    data = array.array("f", tensor.flatten().tolist())
    if sys.byteorder != "little":
        data.byteswap()
    with path.open("xb") as f:
        data.tofile(f)


def features(src, raw):
    n = sum(SIZES)
    if raw:
        with raw.open("rb") as f:
            data = array.array("f")
            data.fromfile(f, n * 80)
        if sys.byteorder != "little":
            data.byteswap()
        return torch.tensor(data.tolist()).reshape(n, 80), "user mel"
    voice = src / "assets" / "token2wav.safetensors"
    if voice.exists():
        from safetensors import safe_open
        with safe_open(str(voice), framework="pt", device="cpu") as f:
            mel = f.get_tensor("token2wav.voice.mel").float()
        # Use a voiced region, not possible leading silence.
        start = max(0, (len(mel) - n) // 2)
        return mel[start:start + n].clone(), "packaged speaker mel"
    t = torch.arange(n)[:, None] / 50
    k = torch.arange(80)[None, :]
    x = -9 + 4 * (k * .13 + 2 * t).cos() + .8 * (k * .5 - 81 * t).sin()
    return x, "synthetic"


class Reference:
    def __init__(self, path):
        if path.stat().st_size != 83224239 or hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
            raise ValueError("expected openbmb/MiniCPM-o-5_5 360ce87c hift.pt")
        self.params = torch.load(path, map_location="cpu", weights_only=True)
        self.used = set()
        self.hann = (.5 - .5 * (torch.arange(16, dtype=torch.float64) * math.tau / 16).cos()).float()
        # The oscillator consumes rand_ini, then creates a 300 s uniform
        # table. Only materialize the samples covered by the fixture.
        g = torch.Generator(device="cpu").manual_seed(SEED)
        torch.rand(1, 9, generator=g)
        self.noise = torch.rand(1, sum(SIZES) * HOP, 9, generator=g)
        self.phase = torch.zeros(1, 1, 9, dtype=torch.float64)

    def get(self, name):
        self.used.add(name)
        return self.params[name]

    @lru_cache(None)
    def kernel(self, p):
        dtype = torch.float64 if p.startswith("f0_predictor.") else torch.float32
        if p + ".weight" in self.params:
            w = self.get(p + ".weight").to(dtype)
        else:
            g = self.get(p + ".parametrizations.weight.original0").to(dtype)
            v = self.get(p + ".parametrizations.weight.original1").to(dtype)
            w = torch._weight_norm(v, g, 0)
        return w, self.get(p + ".bias").to(dtype)

    def conv(self, x, p, dilation=1, stride=1, right=False, final=True):
        w, b = self.kernel(p)
        pad = (w.size(-1) - 1) * dilation if stride == 1 else stride - 1
        if not right:
            x = F.pad(x, (pad, 0))
        elif final:
            x = F.pad(x, (0, pad))
        return F.conv1d(x, w, b, dilation=dilation, stride=stride)

    def pitch(self, x, final):
        x = x.double()
        for i in range(0, 10, 2):
            x = F.elu(self.conv(x, f"f0_predictor.condnet.{i}", right=i == 0, final=final))
        return F.linear(x.transpose(1, 2), *self.kernel("f0_predictor.classifier")).abs().float()

    def excitation(self, f0, offset):
        delta = (f0 * torch.arange(1, 10) / 24000).remainder(1)
        cycles = delta.double().cumsum(1) * HOP + self.phase
        self.phase = cycles[:, -1:].remainder(1)
        sine = (cycles.remainder(1) * math.tau).sin().float()
        voiced = (f0 > 10).float()
        signal = (sine * .1 * voiced).repeat_interleave(HOP, dim=1)
        noise = (voiced * .003 + (1 - voiced) * .1 / 3).repeat_interleave(HOP, dim=1)
        signal += noise * self.noise[:, offset * HOP:offset * HOP + signal.size(1)]
        return F.linear(signal, *self.kernel("m_source.l_linear")).tanh().squeeze(-1)

    def block(self, x, p):
        for j, dilation in enumerate((1, 3, 5)):
            y = x
            for branch, d in ((1, dilation), (2, 1)):
                a = self.get(f"{p}.activations{branch}.{j}.alpha")[None, :, None]
                y = y + (y * a).sin().square() * (1 / (a + 1e-9))
                y = self.conv(y, f"{p}.convs{branch}.{j}", dilation=d)
            x = x + y
        return x

    def decode(self, x, source, final):
        z = torch.stft(source, 16, 4, window=self.hann, return_complex=True)
        spec = torch.cat([z.real, z.imag], 1)
        x = self.conv(x, "conv_pre", right=True, final=final)
        if not final:
            spec = spec[..., :-4 * 120]
        for i, (up, down) in enumerate(((8, 15), (5, 3), (3, 1))):
            x = self.conv(F.interpolate(F.leaky_relu(x, .1), scale_factor=up), f"ups.{i}")
            if i == 2:
                x = F.pad(x, (1, 0), "reflect")
            y = self.conv(spec, f"source_downs.{i}", stride=down)
            x = x + self.block(y, f"source_resblocks.{i}")
            x = sum(self.block(x, f"resblocks.{3 * i + j}") for j in range(3)) / 3
        x = self.conv(F.leaky_relu(x), "conv_post")
        z = torch.polar(x[:, :9].exp().clamp_max(100), x[:, 9:].sin())
        pcm = torch.istft(z, 16, 4, window=self.hann)[0].clamp(-.99, .99)
        return pcm if final else pcm[:-HOP]

    def stream(self, raw):
        mel = raw.T[None].clone()
        mel[..., :2] = mel[..., :SIZES[0]].amin(-1, keepdim=True)
        received = voiced = emitted = 0
        pcm, pitch, packets = [], [], []
        source = torch.empty(1, 0)
        for size in (*SIZES, 0):
            final = size == 0
            before = emitted
            for part in range(0, max(size, 1), 16):
                received += min(size - part, 16)
                available = received if final else max(0, received - 3)
                if available > voiced:
                    start = max(0, voiced - 8)
                    f0 = self.pitch(mel[..., start:received], final)[:, voiced - start:]
                    pitch.append(f0.flatten())
                    source = torch.cat((source, self.excitation(f0, voiced)), dim=1)
                    voiced = available
                ready = voiced if final else max(0, voiced - 5)
                if ready > emitted:
                    start = max(0, emitted - 31)
                    chunk = self.decode(mel[..., start:voiced], source[..., start * HOP:], final)
                    fresh = chunk[(emitted - start) * HOP:]
                    assert fresh.numel() == (ready - emitted) * HOP
                    pcm.append(fresh)
                    emitted = ready
            count = (emitted - before) * HOP
            packets.append(count + 8 * HOP if count and before == 0 and not final else count)
        signal = torch.cat(pcm)
        t = torch.arange(signal.numel(), dtype=torch.float64)
        signal *= (.5 - .5 * (math.pi * ((t - 6 * HOP).abs() / 720).clamp_max(1)).cos()).float()
        if self.used != self.params.keys():
            raise ValueError(f"unused tensors: {self.params.keys() - self.used}")
        return F.pad(signal, (8 * HOP, 0)), torch.cat(pitch), packets


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mel", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose an unused output directory")
    torch.set_num_threads(args.threads)
    mel, kind = features(args.src, args.mel)
    assert mel.shape == (sum(SIZES), 80) and mel.isfinite().all()
    model = Reference(args.src / "assets/token2wav_causal_vocoder/hift.pt")
    pcm, pitch, packets = model.stream(mel)
    assert pitch.numel() == len(mel) and pcm.numel() == sum(packets) and pcm.isfinite().all()
    meta = dict(seed=SEED, sizes=SIZES, packets=packets, input=kind, tensors=len(model.used),
                torch=torch.__version__, rate=24000, samples=pcm.numel())
    args.out.mkdir(parents=True)
    write(args.out / "mel.f32", mel)
    write(args.out / "f0.f32", pitch)
    write(args.out / "pcm.f32", pcm)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
