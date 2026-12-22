#!/usr/bin/env python3
"""The figures of the Nemotron-Labs-Cascade-3-30B-A3B page, in English, Russian and Chinese, from measured numbers.
card_figures.py GPU.json CPU.json OUT_DIR          (rsvg-convert on PATH)
card_figures.py --l4 Q4TP.json Q8_2F.json OUT_DIR  (the two files on an NVIDIA L4 over Vulkan)

GPU.json / CPU.json: the rows `speedtest.py` writes over a running `cortiq serve`
({"prompt_tokens", "ttft_s", "decode_tok_s"} per prompt length). Writes speed_metal_<lang>.png: the GPU frame
against the processor on the same Mac, first token and decode against the prompt's length. With --l4:
speed_vulkan_<lang>.png, q4tp against q8_2f on the L4."""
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
SUB_L4 = {
    "en": "Nemotron-Labs Cascade-3 30B-A3B, cortiq 0.9.60 serve, Vulkan, greedy, thinking off.",
    "ru": "Nemotron-Labs Cascade-3 30B-A3B, cortiq 0.9.60 serve, Vulkan, жадный выбор, без размышлений.",
    "zh": "Nemotron-Labs Cascade-3 30B-A3B，cortiq 0.9.60 serve，Vulkan，贪心解码，关闭思考。",
}
TITLE_L4 = {
    "en": "The two files on one NVIDIA L4",
    "ru": "Два файла на одной NVIDIA L4",
    "zh": "两个文件在同一块 NVIDIA L4 上",
}
af.ctx_label = lambda c: f"{c / 1000:.1f}K" if c < 1000 else f"{round(c / 1000, 1):g}K"


def rows(path):
    return [{"ctx": r["prompt_tokens"], "ttft": r["ttft_s"], "decode": r["decode_tok_s"]} for r in json.load(open(path))]


def l4(q4, q8, out):
    for a, b in zip(q4, q8):
        b["ctx"] = a["ctx"]
    af.cf.out = out
    os.makedirs(out, exist_ok=True)
    for lang in ("en", "ru", "zh"):
        af.T[lang]["sub"] = SUB_L4[lang]
        af.fig(lang, "vulkan", TITLE_L4[lang], "speed", [(q8, af.ORANGE, 3, "q8_2f"), (q4, af.BLUE, 5, "q4tp")], [("first", "ttft"), ("dec", "decode")])


if __name__ == "__main__":
    if sys.argv[1] == "--l4":
        l4(rows(sys.argv[2]), rows(sys.argv[3]), sys.argv[4])
        sys.exit(0)
    gpu, cpu = rows(sys.argv[1]), rows(sys.argv[2])
    for a, b in zip(gpu, cpu):  # the same prompts: a token more or less from the template is the same length
        b["ctx"] = a["ctx"]
    af.cf.out = sys.argv[3]
    os.makedirs(af.cf.out, exist_ok=True)
    for lang in ("en", "ru", "zh"):
        af.T[lang]["sub"] = SUB[lang]
        c, g = NAMES[lang]
        af.fig(lang, "metal", TITLE[lang], "speed", [(cpu, af.GREY, 3, c), (gpu, af.BLUE, 5, g)], [("first", "ttft"), ("dec", "decode")])
