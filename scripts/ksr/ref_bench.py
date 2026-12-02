#!/usr/bin/env python3
"""The reference (PyTorch, the model repository's ksr_torch.py, bfloat16) on the same pictures as bench.sh, the second
pass in one process: ref_bench.py MODEL_DIR VAE_DIR IN_DIR SIDE... One JSON line a size."""
import glob, json, os, subprocess, sys, time
import numpy as np, torch
from PIL import Image

model_dir, vae_dir, ind, sides = sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4:]]
sys.path.insert(0, os.path.join(model_dir, "comfyui/ComfyUI-Kandinsky-ImageSR"))
import ksr_torch as K
from diffusers import AutoencoderKL

base = int(subprocess.check_output("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True).split()[0])
dev, dt = "cuda", torch.bfloat16
model = K.load_transformer(glob.glob(os.path.join(model_dir, "*2.7B.safetensors"))[0], "bfloat16").to(dev).eval()
vae = AutoencoderKL.from_pretrained(vae_dir, torch_dtype=dt).to(dev).eval()
t = K.resolve_t(4); ti = torch.tensor([K.t_index(t, model.baked)], device=dev)
encode = lambda px: vae.encode(px.permute(0, 3, 1, 2).to(dev, dt) * 2 - 1).latent_dist.mean.float() * K.VAE_SCALE
step = lambda z: model(z.to(dev), ti).float()


def decode(z):
    px = vae.decode((z / K.VAE_SCALE).to(dev, dt)).sample.float()
    return ((px.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1)


with torch.inference_mode():
    for s in sides:
        img = torch.from_numpy(np.asarray(Image.open(f"{ind}/in_{s // 4}.png").convert("RGB"), np.float32) / 255)
        for _ in range(2):
            t0 = time.time(); K.upscale_image(img, 4, t, step, encode, decode); torch.cuda.synchronize(); wall = time.time() - t0
        used = int(subprocess.check_output("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True).split()[0])
        print(json.dumps({"side": s, "backend": "ref", "total_s": wall, "vram_mb": used - base}), flush=True)
