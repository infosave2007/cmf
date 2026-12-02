#!/usr/bin/env python3
"""Image metrics of upscaled sets: metrics.py OUT.json NAME=DIR ... --ref DIR --gt DIR [--suffix _x4]

PSNR and SSIM (RGB, 0..1) and LPIPS (AlexNet) of every <scene><suffix>.png against the reference run's picture of the
same name (--ref) and against the original <scene>.png (--gt); the mean of the scenes for each.
"""
import argparse, glob, json, os
import numpy as np, torch, lpips
from PIL import Image
from skimage.metrics import structural_similarity

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("sets", nargs="+"); ap.add_argument("--ref"); ap.add_argument("--gt"); ap.add_argument("--suffix", default="_x4")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
load = lambda p: np.asarray(Image.open(p).convert("RGB"), np.float32) / 255
ten = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].to(dev) * 2 - 1


def score(x, y):
    mse = float(np.mean((x - y) ** 2))
    with torch.inference_mode():
        lp = float(net(ten(x), ten(y)))
    return {"psnr": min(99.0, -10 * np.log10(max(mse, 1e-12))), "ssim": float(structural_similarity(x, y, channel_axis=2, data_range=1.0)), "lpips": lp}


res = {}
for spec in a.sets:
    name, d = spec.split("=")
    rows = {}
    for p in sorted(glob.glob(os.path.join(d, f"*{a.suffix}.png"))):
        scene = os.path.basename(p)[: -len(a.suffix) - 4]
        x = load(p); r = {}
        if a.ref and os.path.exists(os.path.join(a.ref, os.path.basename(p))):
            r["ref"] = score(x, load(os.path.join(a.ref, os.path.basename(p))))
        if a.gt and os.path.exists(os.path.join(a.gt, scene + ".png")):
            g = load(os.path.join(a.gt, scene + ".png"))
            if g.shape == x.shape:
                r["gt"] = score(x, g)
        rows[scene] = r
    mean = {k: {m: float(np.mean([r[k][m] for r in rows.values() if k in r])) for m in ("psnr", "ssim", "lpips")} for k in ("ref", "gt") if any(k in r for r in rows.values())}
    res[name] = {"n": len(rows), "mean": mean, "rows": rows}
    print(name, len(rows), json.dumps({k: {m: round(v, 4) for m, v in x.items()} for k, x in mean.items()}), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
