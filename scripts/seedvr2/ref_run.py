#!/usr/bin/env python3
"""Reference run of SeedVR2 — the picture path of the SeedVR2VideoUpscaler
node (ComfyUI-SeedVR2_VideoUpscaler), one picture at a time as the production
workflow does (batch_size 1, one frame per batch), with the node's own model
classes (src/models/dit_7b, dit_3b, video_vae_v3).

  ref_run.py --dit CKPT --vae CKPT --image PIC.png --out OUTDIR
      [--variant 7b|3b] [--resolution N] [--max-resolution N] [--factor 4]
      [--prec float32|bfloat16|float16] [--device cuda|cpu]
      [--color lab|wavelet|none] [--seed 42]
      [--noise-file noise.f32] [--dump-noise noise.f32]
      [--latent-file latent.f32 --latent-size HxW] [--tile N] [--dump DIR]

Writes OUTDIR/<name>.png (alpha from the source resized LANCZOS, as
`cortiq upscale --alpha original` does).
With --dump: the stages of the picture as raw little-endian float32 files
(tf, latent, noise, vel, x0, decoded, final) and, with --hooks, the model's
intermediate activations (h_* for the DiT, e_* / d_* for the VAE).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch


class DummyDebug:
    def log(self, *a, **k):
        pass

    def __getattr__(self, name):
        return lambda *a, **k: None


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node-dir", default="/app/ComfyUI/custom_nodes/seedvr2_videoupscaler")
    ap.add_argument("--variant", default="7b")
    ap.add_argument("--dit", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--image", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--resolution", type=int, default=None)
    ap.add_argument("--max-resolution", type=int, default=None)
    ap.add_argument("--factor", type=float, default=4.0)
    ap.add_argument("--prec", default="float32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--color", default="lab")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--noise-file", default="")
    ap.add_argument("--dump-noise", default="")
    ap.add_argument("--latent-file", default="")
    ap.add_argument("--latent-size", default="", help="HxW of --latent-file in latent pixels")
    ap.add_argument("--tile", type=int, default=0, help="the VAE in the node's tiles of this many pixels, an eighth shared")
    ap.add_argument("--dump", default="")
    ap.add_argument("--hooks", action="store_true")
    ap.add_argument("--timings", default="")
    return ap.parse_args()


def main():
    a = parse()
    if a.prec == "float32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[a.prec]
    dev = torch.device(a.device)
    stage = {}

    def timed(name, fn):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        s = time.time()
        r = fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        stage[name] = stage.get(name, 0.0) + time.time() - s
        return r

    sys.path.insert(0, a.node_dir)
    from PIL import Image, ImageOps
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from torchvision.transforms import functional as TVF
    from torchvision.transforms import InterpolationMode
    from src.common.config import create_object, load_config
    import src.utils.model_registry  # noqa: F401  (registers the model classes)
    from src.utils.color_fix import lab_color_transfer, wavelet_reconstruction

    t0 = time.time()
    cfg = load_config(os.path.join(a.node_dir, "configs_%s/main.yaml" % a.variant))
    with torch.device("meta"):
        dit = create_object(cfg.dit.model)
    sd = load_file(a.dit)
    pos = sd.pop("positive_conditioning")
    neg = sd.pop("negative_conditioning")
    for k in list(sd.keys()):
        if sd[k].dtype != dtype:
            sd[k] = sd[k].to(dtype)
    dit.load_state_dict(sd, strict=True, assign=True)
    del sd
    for m in dit.modules():
        for name, b in list(m._buffers.items()):
            if b is not None and b.device.type == "meta":
                m._buffers[name] = torch.zeros(b.shape, dtype=b.dtype, device=dev)
    dit = dit.to(dev).eval()
    for p in dit.parameters():
        p.requires_grad_(False)

    vae_yaml = load_config(os.path.join(a.node_dir, "src/models/video_vae_v3/s8_c16_t4_inflation_sd3.yaml"))
    vmodel_cfg = OmegaConf.merge(cfg.vae.model, vae_yaml)
    with torch.device("meta"):
        vae = create_object(vmodel_cfg)
    vsd = load_file(a.vae)
    for k in list(vsd.keys()):
        if vsd[k].dtype != dtype:
            vsd[k] = vsd[k].to(dtype)
    vae.load_state_dict(vsd, strict=True, assign=True)
    del vsd
    for m in vae.modules():
        for name, b in list(m._buffers.items()):
            if b is not None and b.device.type == "meta":
                m._buffers[name] = torch.zeros(b.shape, dtype=b.dtype, device=dev)
    vae = vae.to(dev).eval()
    vae.set_causal_slicing(**OmegaConf.to_object(cfg.vae.slicing))
    vae.debug = None  # the tiled paths look for it
    load_s = time.time() - t0

    dump_dir = a.dump
    hooks_registered = []

    def dumpf(name, t):
        if not dump_dir:
            return
        os.makedirs(dump_dir, exist_ok=True)
        arr = np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)
        arr.tofile(os.path.join(dump_dir, name))

    if dump_dir and a.hooks:
        def hook(name, pick):
            def fn(mod, inp, out):
                v = pick(out) if pick else out
                dumpf(name, v)
            hooks_registered.append(dit.blocks[0].register_forward_hook(hook("h_b0_out_vid.f32", lambda o: o[0])))
            hooks_registered.append(dit.blocks[0].register_forward_hook(hook("h_b0_out_txt.f32", lambda o: o[1])))
        def add(mod, name, pick=None):
            def fn(m, inp, out):
                v = pick(out) if pick else out
                dumpf(name, v)
            hooks_registered.append(mod.register_forward_hook(fn))

        add(dit.emb_in, "h_emb.f32")
        add(dit.txt_in, "h_txt_in.f32")
        add(dit.vid_in, "h_vid_in.f32", lambda o: o[0])
        add(dit.blocks[0], "h_b0_tmp.f32", lambda o: o[0])
        # block 0 internals: hooks on submodules, outputs
        add(dit.blocks[0].attn.proj_qkv, "h_b0_qkv_vid.f32", lambda o: o[0])
        add(dit.blocks[0].attn.proj_qkv, "h_b0_qkv_txt.f32", lambda o: o[1])
        add(dit.blocks[0].attn, "h_b0_attn_vid.f32", lambda o: o[0])
        add(dit.blocks[0].attn, "h_b0_attn_txt.f32", lambda o: o[1])
        add(dit.blocks[0].mlp, "h_b0_mlp_vid.f32", lambda o: o[0])
        add(dit.blocks[0].mlp, "h_b0_mlp_txt.f32", lambda o: o[1])
        add(dit.blocks[1], "h_b1_out_vid.f32", lambda o: o[0])
        add(dit.blocks[-1], "h_blast_out_vid.f32", lambda o: o[0])
        add(dit.vid_out, "h_vid_out.f32", lambda o: o[0])

    # ---- input transform (prepare_video_transforms: SideResize, clamp,
    # DivisiblePad(16), Normalize(0.5,0.5), TCHW -> CTHW) ----
    tiles = dict(tiled=True, tile_size=(a.tile, a.tile), tile_overlap=(a.tile // 8, a.tile // 8)) if a.tile else {}
    latent_file = a.latent_file
    if not latent_file:
        # upright, as the engine reads a photograph turned by its EXIF
        im = ImageOps.exif_transpose(Image.open(a.image))
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        alpha0 = im.convert("RGBA").getchannel("A") if has_alpha else None
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        h0, w0 = rgb.shape[:2]
        res = a.resolution if a.resolution is not None else int(round(min(w0, h0) * a.factor))
        limit = a.max_resolution if a.max_resolution is not None else int(round(max(w0, h0) * a.factor))
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None]
        x = TVF.resize(x, res, InterpolationMode.BICUBIC, antialias=True)
        if limit and max(x.shape[-2:]) > limit:
            hh, ww = x.shape[-2:]
            sc = limit / max(hh, ww)
            x = TVF.resize(x, (round(hh * sc), round(ww * sc)), InterpolationMode.BICUBIC, antialias=True)
        x = x.clamp(0.0, 1.0)
        true_h = (x.shape[-2] // 2) * 2
        true_w = (x.shape[-1] // 2) * 2
        ph = (16 - x.shape[-2] % 16) % 16
        pw = (16 - x.shape[-1] % 16) % 16
        if ph or pw:
            x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="constant", value=0.0)
        tf = (x - 0.5) / 0.5  # [1, 3, Hp, Wp] in [-1, 1]
        dumpf("tf.f32", tf)

        scale = 0.9152
        with torch.no_grad():
            z = timed("encode", lambda: vae.encode(tf.to(dev, dtype).unsqueeze(2), **tiles).latent)  # [1,16,h,w]
        latent = (z.unsqueeze(2).permute(0, 2, 3, 4, 1) * scale)[0]  # [1, h, w, 16]
        dumpf("latent.f32", latent)

        t_, h_, w_ = latent.shape[:3]
        if a.noise_file:
            noise = torch.from_numpy(np.fromfile(a.noise_file, np.float32).reshape(t_, h_, w_, 16)).to(dev, dtype)
        else:
            torch.manual_seed(a.seed)
            noise = torch.randn((t_, h_, w_, 16), device=dev, dtype=dtype)
        if a.dump_noise:
            np.ascontiguousarray(noise.float().cpu().numpy(), dtype=np.float32).tofile(a.dump_noise)
        dumpf("noise.f32", noise)

        ones = torch.ones((t_, h_, w_, 1), device=dev, dtype=dtype)
        cond = torch.cat([latent, ones], dim=-1)
        vid = torch.cat([noise, cond], dim=-1).reshape(-1, 33)
        vid_shape = torch.tensor([[t_, h_, w_]], dtype=torch.long).to(dev)
        txt = pos.to(dev, dtype)
        txt_shape = torch.tensor([[txt.shape[0]]], dtype=torch.long).to(dev)
        ts = torch.tensor([1000.0], device=dev, dtype=dtype)
        with torch.no_grad():
            vel = timed("dit", lambda: dit(vid=vid, txt=txt, vid_shape=vid_shape,
                                           txt_shape=txt_shape, timestep=ts).vid_sample)
        vel = vel.reshape(t_, h_, w_, 16)
        x0 = noise - vel
        dumpf("vel.f32", vel)
        dumpf("x0.f32", x0)
        z_dec = x0
    else:
        h_, w_ = (int(v) for v in a.latent_size.split("x"))
        t_ = 1
        x0 = torch.from_numpy(np.fromfile(latent_file, np.float32).reshape(t_, h_, w_, 16)).to(dev, dtype)
        true_h = true_w = 0
        z_dec = x0

    scale = 0.9152
    with torch.no_grad():
        dec = timed("decode", lambda: vae.decode((z_dec / scale).permute(3, 0, 1, 2).unsqueeze(0), **tiles).sample)  # [1,3,Hp,Wp]
    if a.latent_file:
        dumpf("decoded_raw.f32", dec)
        print("decoded shape", tuple(dec.shape), "stage", json.dumps(stage))
        print(json.dumps({"shape": list(dec.shape), "load_s": load_s, "stage": stage}))
        return
    dec = dec[:, :, :true_h, :true_w]
    dumpf("decoded.f32", dec)

    style = tf[:, :, :true_h, :true_w].to(dev)
    if a.color == "lab":
        out = timed("color", lambda: lab_color_transfer(dec, style, DummyDebug(), luminance_weight=0.8))
    elif a.color == "wavelet":
        out = timed("color", lambda: wavelet_reconstruction(dec, style, DummyDebug()))
    else:
        out = dec
    dumpf("final.f32", out)

    img = out.clamp(-1.0, 1.0).mul(0.5).add(0.5)
    arr = img[0].permute(1, 2, 0).float().cpu().numpy()
    u8 = np.clip(255.0 * arr, 0, 255).astype(np.uint8)
    pil = Image.fromarray(u8)
    if alpha0 is not None:
        alpha = alpha0
        if alpha.size != pil.size:
            alpha = alpha.resize(pil.size, Image.LANCZOS)
        pil = pil.convert("RGBA")
        pil.putalpha(alpha)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        pil.save(a.out)
    if dump_dir:
        meta = {
            "prec": a.prec, "color": a.color, "seed": a.seed,
            "input": [w0, h0], "true": [true_w, true_h], "padded": [int(tf.shape[-1]), int(tf.shape[-2])],
            "latent_shape": [int(t_), int(h_), int(w_), 16],
            "tf": list(tf.shape), "latent": [int(t_), int(h_), int(w_), 16],
            "decoded": list(dec.shape), "final": list(out.shape),
            "stage": stage, "load_s": load_s,
        }
        json.dump(meta, open(os.path.join(dump_dir, "meta.json"), "w"), indent=1)
    print(json.dumps({"out": a.out, "size": pil.size, "mode": pil.mode, "load_s": load_s, "stage": stage}))


if __name__ == "__main__":
    main()
