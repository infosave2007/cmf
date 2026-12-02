#!/usr/bin/env python3
"""Reference run of Kandinsky ImageSR 2.0 Prune 2.7B (the repository's own ksr_torch.py, diffusers' FLUX.1 VAE).

  ref_run.py MODEL_DIR VAE_DIR IN_DIR OUT_DIR [--prec bfloat16] [--factors 4] [--scenes a,b] [--dump SCENE]

Every input is taken as PNG (a JPEG is converted once, so both runtimes read the same pixels). Writes
OUT_DIR/<scene>_x<f>.png and times.json; with --dump the first tile's stages of one scene as raw float32 files.
"""
import argparse, glob, json, os, sys, time
import numpy as np, torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("vae"); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--prec", default="bfloat16"); ap.add_argument("--factors", default="4")
ap.add_argument("--scenes", default=""); ap.add_argument("--dump", default="")
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.model, "comfyui/ComfyUI-Kandinsky-ImageSR"))
import ksr_torch as K
from diffusers import AutoencoderKL

dev = "cuda"
if a.prec == "float32":          # plain f32 convolutions: cuDNN rounds to TF32 otherwise
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
dt = K.DTYPES[a.prec]
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
model = K.load_transformer(glob.glob(os.path.join(a.model, "*2.7B.safetensors"))[0], a.prec).to(dev).eval()
vae = AutoencoderKL.from_pretrained(a.vae, torch_dtype=dt).to(dev).eval()
load_s = time.time() - t0
stage = {}


def timed(name, fn):
    torch.cuda.synchronize(); s = time.time()
    r = fn()
    torch.cuda.synchronize(); stage[name] = stage.get(name, 0.0) + time.time() - s
    return r


def encode(px):
    x = px.permute(0, 3, 1, 2).to(dev, dt) * 2 - 1
    return timed("encode", lambda: vae.encode(x).latent_dist.mean.float() * K.VAE_SCALE)


def decode(z):
    px = timed("decode", lambda: vae.decode((z / K.VAE_SCALE).to(dev, dt)).sample.float())
    return ((px.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1)


rows = []
names = sorted(glob.glob(os.path.join(a.inp, "*.jpg")) + glob.glob(os.path.join(a.inp, "*.png")))
want = [s for s in a.scenes.split(",") if s]
with torch.inference_mode():
    for path in names:
        scene = os.path.splitext(os.path.basename(path))[0]
        if want and not any(scene.startswith(w) for w in want):
            continue
        im = Image.open(path).convert("RGB")
        img = torch.from_numpy(np.asarray(im, np.float32) / 255)
        for f in (int(x) for x in a.factors.split(",")):
            t = K.resolve_t(f, creativity=4)
            ti = torch.tensor([K.t_index(t, model.baked)], device=dev)
            step = lambda z: timed("step", lambda: model(z.to(dev), ti).float())
            if a.dump and scene.startswith(a.dump):
                lq = K.TILE // f
                x = img.permute(2, 0, 1)[None]
                if img.shape[0] < lq or img.shape[1] < lq:
                    x = torch.nn.functional.pad(x, (0, max(0, lq - img.shape[1]), 0, max(0, lq - img.shape[0])), mode="replicate")
                up = torch.nn.functional.interpolate(x[:, :, :lq, :lq], size=(K.TILE, K.TILE), mode="bicubic", align_corners=False).clamp(0, 1)
                z = encode(up.permute(0, 2, 3, 1).contiguous()); v = step(z); zc = z - t * v; px = decode(zc)
                d = os.path.join(a.out, f"dump_{a.prec}_x{f}"); os.makedirs(d, exist_ok=True)
                for n, ten in (("up", up), ("z", z), ("v", v), ("zc", zc), ("px", px)):
                    ten.float().cpu().numpy().tofile(os.path.join(d, n + ".f32"))
                json.dump({"scene": scene, "factor": f, "t": t, "shapes": {"up": list(up.shape), "z": list(z.shape), "px": list(px.shape)}}, open(os.path.join(d, "meta.json"), "w"))
            stage.clear(); torch.cuda.reset_peak_memory_stats(); s = time.time()
            out = K.upscale_image(img, f, t, step, encode, decode)
            wall = time.time() - s
            Image.fromarray((out.clamp(0, 1) * 255 + 0.5).byte().numpy()).save(os.path.join(a.out, f"{scene}_x{f}.png"))
            row = {"scene": scene, "factor": f, "in": list(img.shape[:2]), "out": list(out.shape[:2]),
                   "tiles": K.count_tiles(img.shape[0], img.shape[1], f), "wall": wall, **{k: round(v, 4) for k, v in stage.items()},
                   "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
            rows.append(row); print(json.dumps(row), flush=True)
json.dump({"prec": a.prec, "load_s": load_s, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": rows},
          open(os.path.join(a.out, f"times_{a.prec}.json"), "w"), indent=1)
print("REF_DONE", flush=True)
