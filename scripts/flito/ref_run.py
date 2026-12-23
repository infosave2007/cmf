#!/usr/bin/env python3
"""FLiTo reference run for `cortiq sculpt --check DIR`.

Runs the authors' code (github.com/apple/ml-flito) on one cut-out picture in
f32 with autocast off, the start noise drawn here and saved, and dumps every
stage as raw little-endian f32:

    input.png      the picture
    rgba.f32       (518, 518, 4) straight RGBA after the demo's preparation
    cond.f32       (1374, 5120) image tokens
    x0.f32         (8192, 32) start noise
    latent.f32     (8192, 32) unnormalized shape tokens after the one step
    ss.f32         (8, 16, 16, 16) sparse-structure latent
    logits.f32     (64, 64, 64) occupancy logits (z, y, x)
    coords.f32     (N, 3) occupied cell centres in the reference's order
    shape.f32      (N, 640) raw shape head
    color.f32      (N, 3136) raw colour head
    gaussians.ply  the demo's PLY
    meta.json      sizes and seconds

The torch global cross-attention casts f32 to bf16; it is swapped for an f32
one here so the dumps are a clean f32 reference. TRELLIS's decoder is run
in f32 as well.

    python ref_run.py --src ~/flito/src --ckpt flito_1step.ckpt \
        --image picture.png --out dump/ --seed 0
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np


# Training, evaluation, meshing and rendering packages the inference path
# imports but never calls: those missing here get a stub whose calls
# fail loudly. Attention kernels are not stubbed: the code takes its plain
# torch path instead of believing they are there.
STUB = set(
    (
        "Imath OpenEXR cleanfid fast_simplification flex_gemm fused_ssim gsplat jvp_flash_attention kaolin kornia "
        "lpips mlx nvdiffrast open3d plotext plotly pygltflib qoi spz torchdiffeq webdataset xatlas xvfbwrapper "
        "pytorch3d diff_gaussian_rasterization diffoctreerast easydict igraph pandas plyfile pymeshfix pyvista "
        "rembg torchsparse utils3d vox2seq transformers"
    ).split()
)
# TRELLIS's FlexiCubes is a git submodule, for meshes only
STUB_UNDER = ("trellis.representations.mesh.flexicubes.",)


def install_missing_stubs():
    import importlib.abc
    import importlib.machinery
    import importlib.util
    import types

    class StubMeta(type):
        def __getattr__(cls, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return make(f"{cls.__qualname__}.{name}")

    def make(name):
        def fail(*_, **__):
            raise RuntimeError(f"{name}: stub of a package missing from the reference environment")

        return StubMeta(name, (), {"__init__": fail, "__call__": fail})

    class StubModule(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return make(f"{self.__name__}.{name}")

    class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path=None, target=None):
            root = fullname.split(".")[0]
            if fullname.startswith(STUB_UNDER):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            if root not in STUB:
                return None
            if root != fullname:
                if isinstance(sys.modules.get(root), StubModule) or root == "pytorch3d":
                    return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                if f.find_spec(fullname, path, target) is not None:
                    return None
            print(f"[ref] stub for missing package {fullname}", file=sys.stderr)
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

        def create_module(self, spec):
            m = StubModule(spec.name)
            m.__path__ = []
            return m

        def exec_module(self, module):
            pass

    sys.meta_path.append(Finder())


def install_f16_rounding(torch):
    """Every checkpoint `torch.load` reads gives back its tensors of two or
    more non-unit dimensions rounded through f16 (the packer's rule)."""
    orig = torch.load

    def round_tree(o):
        if torch.is_tensor(o):
            if o.is_floating_point() and sum(d > 1 for d in o.shape) >= 2:
                return o.to(torch.float16).to(o.dtype)
            return o
        if isinstance(o, dict):
            return type(o)((k, round_tree(v)) for k, v in o.items())
        if isinstance(o, (list, tuple)) and not hasattr(o, "_fields"):
            return type(o)(round_tree(v) for v in o)
        return o

    def load(*args, **kw):
        return round_tree(orig(*args, **kw))

    torch.load = load


def install_pytorch3d_stub():
    """pytorch3d is imported at module level but only its exact 1-NN is on
    the inference path (if at all): a small torch stand-in, so the reference
    runs without building pytorch3d."""
    import types

    import torch

    def knn_points(p1, p2, K=1, **_):
        assert K == 1, "the stand-in does 1-NN only"
        idx, dist = [], []
        for b in range(p1.shape[0]):
            best_d, best_i = [], []
            for s in range(0, p1.shape[1], 8192):
                d = torch.cdist(p1[b, s : s + 8192].float(), p2[b].float()) ** 2
                v, i = d.min(dim=1)
                best_d.append(v)
                best_i.append(i)
            dist.append(torch.cat(best_d))
            idx.append(torch.cat(best_i))
        return types.SimpleNamespace(dists=torch.stack(dist)[..., None], idx=torch.stack(idx)[..., None], knn=None)

    def unavailable(*_, **__):
        raise RuntimeError("pytorch3d function not available in the reference stand-in")

    ops = types.ModuleType("pytorch3d.ops")
    ops.__path__ = []
    ops.knn_points = knn_points
    ops.sample_farthest_points = unavailable
    ops.ball_query = unavailable
    ops.packed_to_padded = unavailable
    root = types.ModuleType("pytorch3d")
    root.__path__ = []
    root.ops = ops
    sys.modules["pytorch3d"] = root
    sys.modules["pytorch3d.ops"] = ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir holding ml-flito/ and TRELLIS/")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bench", type=int, default=0, help="also time N demo-precision runs (bf16/fp16 autocast)")
    ap.add_argument(
        "--round-f16",
        action="store_true",
        help="round every matrix and kernel to f16 as `cortiq sculpt-pack --quant f16` stores them "
        "(a dequant reference: what is left is the runtime's own error)",
    )
    a = ap.parse_args()

    root = os.path.join(a.src, "ml-flito")
    for p in (os.path.join(root, "src"), os.path.join(root, "libraries", "plibs", "src"), os.path.join(a.src, "TRELLIS")):
        sys.path.insert(0, p)
    import torch
    from PIL import Image

    if a.round_f16:
        install_f16_rounding(torch)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    try:
        import pytorch3d.ops  # noqa: F401
    except ImportError:
        install_pytorch3d_stub()
    install_missing_stubs()
    from plibs import ppoint
    from lito.eval_scripts import st_paper_utils
    from lito.eval_scripts.st_model_utils import load_model
    import lito.trainers.lito_trainer as lito_trainer
    import types as _types

    # the SDF mesh decoder is skipped as on a Mac: it needs TRELLIS's sparse
    # backends (spconv) and plays no part in the Gaussians
    lito_trainer.platform = _types.SimpleNamespace(system=lambda: "Darwin")
    # the training loss's LPIPS network (VGG, downloaded) is not built
    for _cls in list(vars(lito_trainer).values()):
        if isinstance(_cls, type) and "get_lpips_models" in vars(_cls):
            _cls.get_lpips_models = lambda self: setattr(self, "lpips_model", None)

    def cross_f32(packed_query_coord, packed_query, packed_kv_coord, packed_key, packed_value, save_to_cache):
        assert packed_query_coord.batch_size == 1
        q = packed_query.permute(1, 0, 2)[None]
        k = packed_key.permute(1, 0, 2)[None]
        v = packed_value.permute(1, 0, 2)[None]
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return o[0].permute(1, 0, 2).contiguous()

    exact = os.environ.get("FLITO_REF_DEMO_ATTN") != "1"
    if exact:
        ppoint.cross_softmax_attention_with_packed_qkv_pytorch = cross_f32

    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)

    def dump(name, t):
        arr = t.detach().float().cpu().contiguous().numpy() if hasattr(t, "detach") else np.asarray(t, np.float32)
        arr.astype("<f4").tofile(os.path.join(a.out, name))
        return arr.shape

    meta = {"seed": a.seed, "exact_attention": exact}

    # ---- the demo's preparation (crop/pad, INTER_AREA to 518) ----
    t = time.time()
    img = Image.open(a.image)
    assert img.mode == "RGBA", "pass a cut-out RGBA picture"
    shutil.copyfile(a.image, os.path.join(a.out, "input.png"))
    rgba_u8 = np.array(img)
    alpha = rgba_u8[:, :, 3]
    cd = st_paper_utils.determine_crop_and_pad(
        alpha=torch.from_numpy(alpha).float() / 255.0,
        keep_optical_axis=True,
        fill_ratio=0.8,
        th_alpha=0.8,
        pad_x_ratio=0.5,
        pad_y_ratio=0.5,
    )
    rgba = torch.from_numpy(rgba_u8)[cd["crop_y1"] : cd["crop_y2"], cd["crop_x1"] : cd["crop_x2"]].clone()
    rgba = torch.nn.functional.pad(rgba, (0, 0, cd["pad_left"], cd["pad_right"], cd["pad_top"], cd["pad_bottom"]))
    out_np = rgba.numpy()
    import cv2

    side = 518
    av = out_np[..., 3] / 255.0
    pm = out_np[..., :3] / 255.0 * av[..., None]
    pm_ds = cv2.resize(pm, (side, side), interpolation=cv2.INTER_AREA)
    a_ds = np.clip(cv2.resize(av, (side, side), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    st = np.divide(pm_ds, a_ds[..., None], out=np.zeros_like(pm_ds), where=a_ds[..., None] >= 1.0 / 255.0)
    st = np.clip(st, 0.0, 1.0)
    cond_rgba = torch.from_numpy(np.concatenate((st, a_ds[..., None]), axis=-1)).float()
    dump("rgba.f32", cond_rgba)
    meta["prepare_s"] = time.time() - t

    # ---- the generator and tokenizer ----
    t = time.time()
    mdict = load_model(checkpoint_url=a.ckpt, dtype=torch.float, device=dev, load_params=True)
    model = mdict["model"].to(dev).eval()
    stm = model.pretrained_tokenizer
    ssdec = stm.voxel_ss_pipeline.models["sparse_structure_decoder"].to(dev)
    if getattr(ssdec, "use_fp16", False):
        ssdec.convert_to_fp32()
    meta["load_s"] = time.time() - t

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    g = torch.Generator(device="cpu").manual_seed(a.seed)
    x0 = torch.randn(1, model.num_latent, model.dim_latent, generator=g).to(dev)
    dump("x0.f32", x0[0])

    shape_out, color_out = {}, {}
    gsd = stm.gs_decoder
    gsd.gs_output_shape_mlp.register_forward_hook(lambda m, i, o: shape_out.__setitem__("v", o))
    gsd.gs_output_color_mlp.register_forward_hook(lambda m, i, o: color_out.__setitem__("v", o))

    with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
        sync()
        t = time.time()
        cr = cond_rgba.to(dev)[None, None]
        cond = model.get_image_conditioning(straight_rgb=cr[..., :3], alpha=cr[..., 3:4], use_ema=True)
        sync()
        meta["encode_s"] = time.time() - t
        meta["cond_shape"] = list(dump("cond.f32", cond[0]))
        t = time.time()
        x1 = model.imf_sampling(x0=x0, use_ema=True, cfg_scale=1, num_steps=1, cond_tokens=cond, method="euler")
        lat = model.unnormalize_latents_v2(normalized_latents=x1)["feature"]
        sync()
        meta["generate_s"] = time.time() - t
        dump("latent.f32", lat[0])
        t = time.time()
        vd = stm.estimate_occ_grid(latent_token=lat, return_occ_grid=True)
        sync()
        meta["voxels_s"] = time.time() - t
        dump("ss.f32", vd["est_ss_latent"][0])
        dump("logits.f32", vd["est_occ_grid_logit"][0, 0])
        # f32 again: the TRELLIS call inside autocasts to bf16 on CUDA
        logits = ssdec(vd["est_ss_latent"].float())
        dump("logits.f32", logits[0, 0])
        occ = logits.sigmoid() >= 0.5
        bijk = torch.nonzero(occ[:, 0].permute(0, 3, 2, 1), as_tuple=False)
        xyz = (bijk[:, 1:].float() + 0.5) * (2.0 / 64) - 1.0
        meta["cells"] = int(xyz.shape[0])
        dump("coords.f32", xyz)
        t = time.time()
        init = ppoint.PackedPoint(coord=xyz.to(dev), seq_lens=torch.tensor([xyz.shape[0]], device=dev))
        gs = stm.inference_estimate_gaussians(
            fpoint_latent=lat, init_coord_src=None, init_coord=init, attn_backend="pytorch"
        )[0]
        sync()
        meta["gaussians_s"] = time.time() - t
        dump("shape.f32", shape_out["v"])
        dump("color.f32", color_out["v"])

    # the demo's PLY of these Gaussians
    from plibs import gs_utils

    n = gs["xyz_w"].reshape(-1, 3).shape[0]
    gobj = gs_utils.Gaussians(
        sh_degree=3,
        xyz_w=gs["xyz_w"].reshape(n, 3).float().cpu(),
        rgb_sh=gs["rgb_sh"].reshape(n, 16, 3).float().cpu(),
        rgb_sh_dc=None,
        rgb_sh_rest=None,
        scaling_logit=None,
        quaternion_prenorm=None,
        opacity_logit=None,
        scaling=gs["scaling"].reshape(n, 3).float().cpu(),
        quaternion=gs["quaternion"].reshape(n, 4).float().cpu(),
        opacity=gs["opacity"].reshape(n, 1).float().cpu(),
        min_scaling=0,
        scaling_activation_type="none",
    )
    gobj.save_ply(os.path.join(a.out, "gaussians.ply"))
    meta["gaussians"] = n

    if a.bench:
        # the demo's precision on CUDA: bf16 generator, fp16 decoders
        if exact:
            print("note: --bench timings use the f32 cross-attention swap; set FLITO_REF_DEMO_ATTN=1 for the demo's")
        # the demo's precision on the same picture and start noise: how far
        # its own latent and cells are from the f32 ones above
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            cr = cond_rgba.to(dev)[None, None]
            cond_d = model.get_image_conditioning(straight_rgb=cr[..., :3], alpha=cr[..., 3:4], use_ema=True)
            x1_d = model.imf_sampling(x0=x0, use_ema=True, cfg_scale=1, num_steps=1, cond_tokens=cond_d, method="euler")
            lat_d = model.unnormalize_latents_v2(normalized_latents=x1_d)["feature"]
        dump("latent-demo.f32", lat_d[0])
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=True):
            vd_d = stm.estimate_occ_grid(latent_token=lat_d, return_occ_grid=True)
            occ_d = vd_d["est_occ_grid_logit"].float().sigmoid() >= 0.5
        bijk = torch.nonzero(occ_d[:, 0].permute(0, 3, 2, 1), as_tuple=False)
        dump("coords-demo.f32", (bijk[:, 1:].float() + 0.5) * (2.0 / 64) - 1.0)
        runs = []
        for _ in range(a.bench):
            sync()
            t0 = time.time()
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                out = model.inference_sample_latent_imf(cond_rgba=cond_rgba[None, None], ode_num_steps=1, use_ema=True)
            sync()
            t1 = time.time()
            with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=True):
                stm.inference_estimate_gaussians(
                    fpoint_latent=out["unnormalized_latent"],
                    init_coord_src="voxel_decoder",
                    attn_backend="pytorch",
                )
            sync()
            runs.append({"sample_s": t1 - t0, "decode_s": time.time() - t1})
        meta["bench"] = runs
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
