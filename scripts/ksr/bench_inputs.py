#!/usr/bin/env python3
"""in_256.png, in_512.png, in_1024.png and in_2048.png (the x4 inputs of the 1024..8192 pictures) from one of the
repository's 2048 px test scenes: bench_inputs.py SCENE.png OUT_DIR"""
import os, sys
from PIL import Image

im = Image.open(sys.argv[1]).convert("RGB")
os.makedirs(sys.argv[2], exist_ok=True)
for s in (256, 512, 1024, 2048):
    im.resize((s, s), Image.BICUBIC).save(os.path.join(sys.argv[2], f"in_{s}.png"))
