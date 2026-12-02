#!/usr/bin/env python3
"""Before/after sheets for the page: card_examples.py IN_DIR RES_DIR OUT_DIR

IN_DIR/<scene>.png (the model repository's 512 px test scene), RES_DIR/<scene>_x4.png (its x4 result). Each sheet is the
same 1:1 crop twice: the input enlarged x4 bicubically on the left, the result on the right."""
import os, sys
from PIL import Image

SCENES = [("rs_16_portrait_freckles", 900, 700), ("rs_03_fox_grass", 860, 620), ("rs_07_spiderweb_dew", 760, 700),
          ("rs_09_storefront_sign", 700, 700), ("rs_15_watercolor_castle", 700, 600), ("rs_04_kingfisher", 760, 640)]
S = 720
ind, res, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
for name, x, y in SCENES:
    a = Image.open(f"{ind}/{name}.png").convert("RGB")
    b = Image.open(f"{res}/{name}_x4.png").convert("RGB")
    a = a.resize(b.size, Image.BICUBIC)
    x, y = min(x, b.width - S), min(y, b.height - S)
    sheet = Image.new("RGB", (2 * S + 8, S), "white")
    sheet.paste(a.crop((x, y, x + S, y + S)), (0, 0))
    sheet.paste(b.crop((x, y, x + S, y + S)), (S + 8, 0))
    sheet.save(f"{out}/example_{name[6:] if name[:3] == 'rs_' else name}.jpg", quality=90)
    print(name, b.size)
