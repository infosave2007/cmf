#!/usr/bin/env python3
"""The figures of the Nemotron-Labs-Cascade-3-30B-A3B page, in English, Russian and Chinese, from measured numbers.
card_figures.py GPU.json CPU.json OUT_DIR   (rsvg-convert on PATH)

GPU.json / CPU.json: the rows `speedtest.py` writes over a running `cortiq serve`
({"prompt_tokens", "ttft_s", "decode_tok_s"} per prompt length). Writes speed_metal_<lang>.png: the GPU frame
against the processor on the same Mac, first token and decode against the prompt's length."""
import importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("aion_figures", os.path.join(HERE, "..", "aion", "card_figures.py"))
af = importlib.util.module_from_spec(spec)
spec.loader.exec_module(af)  # the line chart every model card shares (scripts/aion), over the SVG writer in scripts/dory

SUB = {
    "en": "Nemotron-Labs Cascade-3 30B-A3B, q4tp, cortiq serve, greedy, thinking off.",
    "ru": "Nemotron-Labs Cascade-3 30B-A3B, q4tp, cortiq serve, жадный выбор, без размышлений.",
    "zh": "Nemotron-Labs Cascade-3 30B-A3B，q4tp，cortiq serve，贪心解码，关闭思考。",
}
TITLE = {
    "en": "The GPU against the processor on the same Mac",
    "ru": "GPU против процессора на одном и том же Mac",
    "zh": "同一台 Mac 上：GPU 与处理器",
}
NAMES = {"en": ("processor", "GPU"), "ru": ("процессор", "GPU"), "zh": ("处理器", "GPU")}
af.ctx_label = lambda c: f"{c / 1000:.1f}K" if c < 1000 else f"{round(c / 1000, 1):g}K"


def rows(path):
    return [{"ctx": r["prompt_tokens"], "ttft": r["ttft_s"], "decode": r["decode_tok_s"]} for r in json.load(open(path))]


if __name__ == "__main__":
    gpu, cpu = rows(sys.argv[1]), rows(sys.argv[2])
    for a, b in zip(gpu, cpu):  # the same prompts: a token more or less from the template is the same length
        b["ctx"] = a["ctx"]
    af.cf.out = sys.argv[3]
    os.makedirs(af.cf.out, exist_ok=True)
    for lang in ("en", "ru", "zh"):
        af.T[lang]["sub"] = SUB[lang]
        c, g = NAMES[lang]
        af.fig(lang, "metal", TITLE[lang], "speed", [(cpu, af.GREY, 3, c), (gpu, af.BLUE, 5, g)], [("first", "ttft"), ("dec", "decode")])
