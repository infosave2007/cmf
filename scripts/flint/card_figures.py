#!/usr/bin/env python3
"""The figures of the Recursive Flint 1.1 CMF page, in English, Russian and Chinese, from the measured numbers.
card_figures.py DATA.json OUT_DIR   (rsvg-convert on PATH)

DATA.json: {"cuda"|"vulkan": {"q2tp": [rows], "q4tp": [rows]}} with a row {"ctx": prompt tokens, "ttft": s,
"decode": tok/s, "vram_gb": peak card memory} (bench_rows.py writes them).
files_<backend>_<lang>.png: first token, decode and peak card memory of both files against the prompt's length."""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dory"))
import card_figures as cf  # scripts/dory: the SVG writer every card figure shares
from card_figures import BLUE, INK, INK2, LINE, ORANGE, TINT, Svg, head

STAND = {
    "en": "NVIDIA L4 (24 GB), Google Colab",
    "ru": "NVIDIA L4 (24 ГБ), Google Colab",
    "zh": "NVIDIA L4（24 GB），Google Colab",
}
BACKEND = {"cuda": "CUDA", "vulkan": "Vulkan"}
T = {
    "en": {
        "title": "Flint 1.1: speed against the prompt's length",
        "sub": "flint-v1.1-q2tp.cmf and flint-v1.1-q4tp.cmf, cortiq 0.9.27, cortiq bench --core, 128 tokens after the prompt.",
        "first": "First token, s", "dec": "Decode, tok/s", "mem": "Peak card memory, GB", "ctx": "prompt, tokens",
        "stand": "Stand", "res": "",
    },
    "ru": {
        "title": "Flint 1.1: скорость в зависимости от длины промпта",
        "sub": "flint-v1.1-q2tp.cmf и flint-v1.1-q4tp.cmf, cortiq 0.9.27, cortiq bench --core, 128 токенов после промпта.",
        "first": "Первый токен, с", "dec": "Генерация, ток/с", "mem": "Пик памяти карты, ГБ", "ctx": "промпт, токенов",
        "stand": "Стенд", "res": "",
    },
    "zh": {
        "title": "Flint 1.1：速度随提示词长度的变化",
        "sub": "flint-v1.1-q2tp.cmf 与 flint-v1.1-q4tp.cmf，cortiq 0.9.27，cortiq bench --core，提示词之后 128 个 token。",
        "first": "首个 token，秒", "dec": "生成，tok/s", "mem": "显存峰值，GB", "ctx": "提示词，token 数",
        "stand": "测试平台", "res": "",
    },
}


def num(lang, v, d=None):
    s = f"{v:.{(1 if v < 100 else 0) if d is None else d}f}"
    return s.replace(".", ",") if lang == "ru" else s


def pill(s, x, y, text):
    w = 18 + 13 * len(text)
    s.rect(x, y - 28, w, 38, TINT, 19, BLUE)
    s.text(x + w / 2, y - 2, text, 21, BLUE, "700", "middle")
    return w


def ctx_label(c):
    return f"{round(c / 1024)}K" if c % 1024 == 0 else f"{c // 1000}K"


def fig(lang, bk, title, name, series, panels):
    """series: [(rows, colour, stroke, label)], the headline one last; panels: [(title key, row key)].
    Each line is named at its end, so the figure has no legend."""
    t = T[lang]
    s = Svg(1600, 700)
    head(s, t, title, t["sub"])
    w = pill(s, 50, 158, BACKEND[bk])
    s.text(50 + w + 16, 156, f"{t['stand']}: {STAND[lang]}", 22, INK, "700")
    ctxs = sorted({r["ctx"] for rows, *_ in series for r in rows})
    gap = 40
    pw = (1500 - gap * (len(panels) - 1)) / len(panels)
    for pi, (tkey, key) in enumerate(panels):
        x0 = 50 + pi * (pw + gap)
        x1 = x0 + pw
        y0, y1 = 580, 250
        s.text(x0, 222, t[tkey], 25, INK, "700")
        vals = [r[key] for rows, *_ in series for r in rows if r.get(key) is not None]
        top = max(vals) * 1.2
        base = 10 ** math.floor(math.log10(top / 4))
        step = next(base * m for m in (1, 2, 5, 10) if top / (base * m) <= 8)
        Y = lambda v: y0 + (y1 - y0) * v / top
        # the prompt's length on a linear axis: memory that grows with the prompt is a straight line
        xr = x1 - 135
        X = lambda c: x0 + 50 + (xr - x0 - 50) * (c - ctxs[0]) / max(ctxs[-1] - ctxs[0], 1)
        v = 0
        while v <= top:
            s.line(x0 + 30, Y(v), xr + 12, Y(v), LINE, 1.5)
            s.text(x0 + 22, Y(v) + 7, f"{v:g}", 18, INK2, "400", "end")
            v += step
        shown = -1e9
        for c in ctxs:
            if X(c) - shown >= 34:
                s.text(X(c), y0 + 30, ctx_label(c), 18, INK2, "400", "middle")
                shown = X(c)
        s.text((x0 + 50 + xr) / 2, y0 + 60, t["ctx"], 18, INK2, "400", "middle")
        ends = []
        # where the two lines coincide (the card's memory on CUDA, say) the headline one is drawn first and the
        # other over it, dashed with small dots, so both show
        by_ctx = [{r["ctx"]: r[key] for r in rows if r.get(key) is not None} for rows, *_ in series]
        shared = set(by_ctx[0]) & set(by_ctx[-1])
        # (within 12 px of each other at every shared length)
        same = len(series) == 2 and shared and all(abs(Y(by_ctx[0][c]) - Y(by_ctx[1][c])) <= 12 for c in shared)
        for rows, col, sw, label in (series[::-1] if same else series):
            dashed = same and sw <= 3
            pts = [(X(r["ctx"]), Y(r[key]), r[key], r["ctx"]) for r in rows if r.get(key) is not None]
            if not pts:
                continue
            s.path("M " + " L ".join(f"{p[0]:.1f} {p[1]:.1f}" for p in pts), INK2 if dashed else col, sw, dash="9 9" if dashed else None)
            for p in pts:
                s.dot(p[0], p[1], 4 if dashed else 7 if sw > 3 else 6, INK2 if dashed else col)
            ends.append([pts[-1], col, label, pts[-2] if len(pts) > 1 else None])
        # a line that runs to the last length is named to the right of its end; names closer than a line of
        # text move apart. A line that stops early is named to the left of its last point, clear of a line that
        # goes on to the right: above it, or below it when the line comes down to it (centred below when another
        # point sits just above).
        full = sorted((e for e in ends if e[0][3] == ctxs[-1]), key=lambda e: e[0][1])
        ys = [e[0][1] + 6 for e in full]
        # until no two names are closer than a line of text: three or more close ends push each other in turn
        for _ in range(50):
            moved = False
            for i in range(1, len(ys)):
                if ys[i] - ys[i - 1] < 23.9:
                    mid = (ys[i] + ys[i - 1]) / 2
                    ys[i - 1], ys[i] = mid - 12, mid + 12
                    moved = True
            if not moved:
                break
        for (last, col, label, _), y in zip(full, ys):
            s.text(last[0] + 14, y, f"{label} {num(lang, last[2], 1 if last[2] < 100 else 0)}", 19, INK if col == BLUE else INK2, "700", "start")
        for last, col, label, prev in (e for e in ends if e[0][3] != ctxs[-1]):
            others = [Y(r[key]) for rows, *_ in series for r in rows if r["ctx"] == last[3] and r.get(key) is not None and Y(r[key]) < last[1] - 1]
            below = any(last[1] - o < 44 for o in others)
            text = f"{label} {num(lang, last[2], 1 if last[2] < 100 else 0)}"
            if below:
                s.text(last[0], last[1] + 32, text, 19, INK if col == BLUE else INK2, "700", "middle")
            elif prev is not None and prev[1] < last[1] - 2:
                s.text(last[0] - 6, last[1] + 30, text, 19, INK if col == BLUE else INK2, "700", "end")
            else:
                s.text(last[0] + 8, last[1] - 16, text, 19, INK if col == BLUE else INK2, "700", "end")
    s.done(f"{name}_{bk}_{lang}")


if __name__ == "__main__":
    data = json.load(open(sys.argv[1]))
    cf.out = sys.argv[2]
    os.makedirs(cf.out, exist_ok=True)
    panels = [("first", "ttft"), ("dec", "decode"), ("mem", "vram_gb")]
    for lang, t in T.items():
        for bk, d in data.items():
            # the default file (q2tp) is the headline line, drawn last
            files = [(d.get("q4tp", []), ORANGE, 3, "q4tp"), (d["q2tp"], BLUE, 5, "q2tp")]
            fig(lang, bk, t["title"], "files", [f for f in files if f[0]], panels)
    print("ok")
