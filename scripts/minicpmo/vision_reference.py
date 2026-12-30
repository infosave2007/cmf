#!/usr/bin/env python3
"""Independent float32 CPU reference for openbmb/MiniCPM-o-5_5 (360ce87c).

    python3 vision_reference.py src vis-ref [--image photo.jpg] [--max-slices 9]
    CMF_GPU=0 CMF_MINICPMO_MODEL=/path/full.cmf CMF_MINICPMO_VISION_REF=/path/vis-ref \
      cargo test --release --locked -p cortiq-engine --lib minicpmo_vision::tests::vision_reference \
      -- --ignored --nocapture --test-threads=1

Reads only vision tensors from local original safetensors. No downloads,
transformers, pickle, or model Python code. Requires numpy, Pillow 13, torch
and safetensors. The RGB image is saved losslessly so JPEG decoder differences
do not enter the processor comparison.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image


def inputs(src):
    cfg = json.loads((src / "config.json").read_text())
    v = cfg["vision_config"]
    if (cfg["model_type"], cfg["version"], cfg["hidden_size"], cfg["downsample_mode"],
            v["image_size"], v["patch_size"], v["hidden_size"], v["num_hidden_layers"],
            v["num_attention_heads"], v["intermediate_size"], v["insert_layer_id"],
            v["window_kernel_size"], v["hidden_act"], v["layer_norm_eps"]) != (
            "minicpmo", "5.5", 2048, "16x", 980, 14, 1152, 27, 16, 4304, 6,
            [2, 2], "gelu_pytorch_tanh", 1e-6):
        raise ValueError("not the expected MiniCPM-o 5.5 vision geometry")
    proc = json.loads((src / "preprocessor_config.json").read_text())
    if (proc["scale_resolution"], proc["patch_size"], proc["max_slice_nums"],
            proc["downsample_mode"], proc["use_image_id"], proc["slice_mode"],
            proc["norm_mean"], proc["norm_std"]) != (448, 14, 9, "16x", True, True,
                                                     [0.5] * 3, [0.5] * 3):
        raise ValueError("unexpected image processor")
    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    idx = {k: v for k, v in idx.items() if k.startswith(("vpm.", "resampler."))}
    if len(idx) != 459 or not all(
            re.fullmatch(r"model-\d{5}-of-00016\.safetensors", f) for f in idx.values()):
        raise ValueError("unexpected vision tensor index")
    return idx, proc


def rgb(path):
    if int(Image.__version__.split(".")[0]) < 13:
        raise ValueError("Pillow 13+ required for the two-pass bicubic resizing order")
    if path:
        with Image.open(path) as image:
            if image.width * image.height > 64_000_000:
                raise ValueError("fixture image must be at most 64 MP")
            return image.convert("RGB")
    # Three non-equivalent views: a 6x11 thumbnail and two 8x8 tiles.
    y, x = np.indices((480, 900))
    channels = (x + 3 * y, (x // 17 ^ y // 11) * 53, x * y // 19 + 7 * y)
    return Image.fromarray(np.stack(channels, axis=-1).astype(np.uint8))


def slice_image(image, limit):
    def align(n, step):
        return max(step, round(n / step) * step)

    def resized(w, h):
        ratio = w / h
        h = int(448 / math.sqrt(ratio))
        w = int(h * ratio)
        w, h = align(w, 56), align(h, 56)
        if w * h > 4096 * 14 * 14:
            raise ValueError("too many patches in one view")
        return w, h

    w, h = image.size
    method = Image.Resampling.BICUBIC
    views = [image.resize(resized(w, h), method)]
    count = min(math.ceil(w * h / 448**2), limit)
    if count <= 1:
        return views, None
    options = [(x, n // x) for n in (count - 1, count, count + 1) if 1 < n <= limit
               for x in range(1, n + 1) if n % x == 0]
    gx, gy = min(options, key=lambda g: abs(math.log(w / h) - math.log(g[0] / g[1])))
    tw, th = resized(align(w, gx) / gx, align(h, gy) / gy)
    full = image.resize((tw * gx, th * gy), method)
    views.extend(full.crop((x, y, x + tw, y + th))
                 for y in range(0, full.height, th) for x in range(0, full.width, tw))
    return views, (gx, gy)


def placeholder(proc, grids, grid):
    text = proc["im_id_start"] + "0" + proc["im_id_end"]
    text += proc["im_start"] + proc["unk"] * math.prod(grids[0]) + proc["im_end"]
    if grid:
        tile = proc["slice_start"] + proc["unk"] * math.prod(grids[1]) + proc["slice_end"]
        text += "\n".join([tile * grid[0]] * grid[1])
    return text


def process(torch, views):
    patches, positions, sizes = [], [], []
    bounds = torch.arange(1 / 70, 1, 1 / 70, dtype=torch.float32)

    def axis(n):
        return torch.bucketize(torch.arange(n, dtype=torch.float32) / n, bounds, right=True)

    for view in views:
        pixels = (np.array(view, dtype=np.float32) / 255 - 0.5) / 0.5
        chw = torch.from_numpy(pixels).permute(2, 0, 1)
        patches.append(torch.nn.functional.unfold(chw, kernel_size=14, stride=14).T)
        h, w = view.height // 14, view.width // 14
        sizes.append((h, w))
        positions.append((axis(h)[:, None] * 70 + axis(w)[None, :]).flatten())
    return torch.cat(patches), torch.cat(positions), sizes


def encode(torch, get, patches, positions, sizes):
    """Packed NaViT input; independent attention per view, then per window."""
    F = torch.nn.functional

    def params(prefix):
        return get(prefix + ".weight"), get(prefix + ".bias")

    def norm(x, prefix):
        return F.layer_norm(x, (x.shape[-1],), *params(prefix), eps=1e-6)

    def linear(x, prefix):
        return F.linear(x, *params(prefix))

    def attention(x, prefix, lengths=None):
        y = norm(x, prefix + ".layer_norm1")
        qkv = [linear(y, f"{prefix}.self_attn.{p}_proj").unflatten(-1, (16, 72)).transpose(1, 2)
               for p in ("q", "k", "v")]
        if lengths is None:  # 2x2 windows as independent batches
            context = F.scaled_dot_product_attention(*qkv)
        else:
            blocks = zip(*(t.split(lengths, dim=2) for t in qkv))
            context = torch.cat([F.scaled_dot_product_attention(*block) for block in blocks], dim=2)
        return x + linear(context.transpose(1, 2).flatten(2), prefix + ".self_attn.out_proj")

    def windows(x):
        parts = []
        for view, (h, w) in zip(x[0].split([h * w for h, w in sizes]), sizes):
            parts.append(view.view(h // 2, 2, w // 2, 2, -1).permute(0, 2, 1, 3, 4)
                         .reshape(-1, 4, 1152))
        return torch.cat(parts)

    def downsample(x, p, activation):
        y = norm(x.flatten(1), p + ".pre_norm")
        y = F.gelu(linear(y, p + ".linear_1"), approximate=activation)
        return linear(y, p + ".linear_2")

    # MiniCPMVImageProcessor packs every patch horizontally into one strip.
    strip = patches.reshape(-1, 3, 14, 14).permute(1, 2, 0, 3).reshape(1, 3, 14, -1)
    z = F.conv2d(strip, *params("vpm.embeddings.patch_embedding"), stride=14)
    x = z.flatten(2).transpose(1, 2) + get("vpm.embeddings.position_embedding.weight")[positions]
    for layer in range(27):
        p = f"vpm.encoder.layers.{layer}"
        x = attention(x, p, [h * w for h, w in sizes])
        y = linear(norm(x, p + ".layer_norm2"), p + ".mlp.fc1")
        x = x + linear(F.gelu(y, approximate="tanh"), p + ".mlp.fc2")
        if layer == 6:
            win = attention(windows(x), "vpm.vit_merger")
            x = (downsample(win, "vpm.vit_merger", "tanh") + win.mean(1)).unsqueeze(0)
            sizes = [(h // 2, w // 2) for h, w in sizes]
    return downsample(windows(norm(x, "vpm.post_layernorm")), "resampler.mlp.0", "none")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--max-slices", type=int, default=9, choices=range(1, 10))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="check config, index and views only")
    args = parser.parse_args()
    idx, proc = inputs(args.src)
    image = rgb(args.image)
    views, grid = slice_image(image, args.max_slices)
    grids = [(im.height // 56, im.width // 56) for im in views]
    tokens = sum(map(math.prod, grids))
    preview = dict(size=image.size, slice_grid=grid, grids=grids, max_slices=args.max_slices,
                   tokens=tokens, tensors=len(idx), shards=dict(Counter(idx.values())))
    if args.dry_run:
        print(json.dumps(preview))
        return
    if args.out.exists():
        parser.error("output directory must not already exist")
    import torch
    from safetensors import safe_open
    torch.set_num_threads(args.threads)
    with torch.inference_mode(), ExitStack() as stack:
        handles = {f: stack.enter_context(safe_open(str(args.src / f), framework="pt", device="cpu"))
                   for f in sorted(set(idx.values()))}
        used = set()

        def get(name):
            used.add(name)
            return handles[idx[name]].get_tensor(name).float()

        patches, positions, sizes = process(torch, views)
        embeddings = encode(torch, get, patches, positions, sizes)
        if used != idx.keys():
            raise RuntimeError(f"unused vision tensors: {idx.keys() - used}")
        if tuple(embeddings.shape) != (tokens, 2048) or not embeddings.isfinite().all():
            raise RuntimeError(f"unexpected vision output: {embeddings.shape}")
        args.out.mkdir(parents=True)
        image.save(args.out / "rgb.png")
        patches.numpy().astype("<f4", copy=False).tofile(args.out / "patches.f32")
        positions.numpy().astype("<i4").tofile(args.out / "positions.i32")
        embeddings.numpy().astype("<f4", copy=False).tofile(args.out / "embeddings.f32")
        meta = dict(preview, torch=torch.__version__, embedding_width=2048,
                    placeholder=placeholder(proc, grids, grid))
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps(preview))


if __name__ == "__main__":
    main()
