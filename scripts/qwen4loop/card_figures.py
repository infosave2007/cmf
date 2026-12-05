#!/usr/bin/env python3
"""The figures of the Looped-Qwen4-35B-A3B CMF page, in English, Russian and Chinese, from the measured numbers.
card_figures.py DATA.json OUT_DIR   (rsvg-convert on PATH)

DATA.json: {"nll": {KIND: {"docs": n, "tokens": n, "nll": [1 pass, 2 passes, 3 passes]}},   KIND: gsm | fix
            "serve": {"t1": [rows], "t2": [rows], "t2_plain": [rows]},        CUDA
            "serve_vulkan": {"t1": [rows], "t2": [rows], "t2_plain": [rows]}}  Vulkan (optional)
A serve row: {"ctx": prompt tokens, "ttft": s, "decode": tok/s, "vram_gb": peak GB} (cortiq serve, the writing task).
loop_nll_cuda_<lang>.png: the negative log-likelihood of the model's own reasoning by pass count;
loop_serve_<cuda|vulkan>_<lang>.png: one pass against two (with the draft head, and two without it) over the prompt's
length, a figure per backend.
The line plot is Flint 1.1's (scripts/flint/card_figures.py): each line named at its end, no legend."""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("flint_figures", os.path.join(HERE, "..", "flint", "card_figures.py"))
ff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ff)  # also puts scripts/dory on the path: the shared SVG writer
import card_figures as cf  # noqa: E402  (scripts/dory)
from card_figures import BLUE, GREY, INK, INK2, LINE, MUTE, ORANGE, Svg, head  # noqa: E402

STAND = {
    "en": "NVIDIA L4 (24 GB), Google Colab",
    "ru": "NVIDIA L4 (24 ГБ), Google Colab",
    "zh": "NVIDIA L4（24 GB），Google Colab",
}
ff.STAND = STAND
COMMON = {
    "en": {"first": "First token, s", "dec": "Decode, tok/s", "mem": "Peak card memory, GB", "ctx": "prompt, tokens", "stand": "Stand", "res": ""},
    "ru": {"first": "Первый токен, с", "dec": "Генерация, ток/с", "mem": "Пик памяти карты, ГБ", "ctx": "промпт, токенов", "stand": "Стенд", "res": ""},
    "zh": {"first": "首个 token，秒", "dec": "生成，tok/s", "mem": "显存峰值，GB", "ctx": "提示词，token 数", "stand": "测试平台", "res": ""},
}
SERVE = {
    "en": ("One pass and two: speed against the prompt's length",
           "Qwen4-35B-A3B q4tp with the loop adapter. cortiq serve, a writing task after N tokens of code, 256 tokens, greedy.",
           "1 pass", "2 passes", "2, no drafts"),
    "ru": ("Один проход и два: скорость в зависимости от длины промпта",
           "Qwen4-35B-A3B q4tp с адаптером цикла. cortiq serve, письмо после N токенов кода, 256 токенов, greedy.",
           "1 проход", "2 прохода", "2, без черновиков"),
    "zh": ("一遍与两遍：速度随提示词长度的变化",
           "Qwen4-35B-A3B q4tp 加循环适配器。cortiq serve，N 个代码 token 后的写作任务，256 个 token，贪心。",
           "1 遍", "2 遍", "2 遍，无草稿"),
}
NLL = {
    "en": {"title": "A second pass of the middle layers lowers the model's loss",
           "sub": "Qwen4-35B-A3B q4tp, cortiq loglik: negative log-likelihood per token of its own reasoning traces; lower is better.",
           "kinds": {"gsm": "GSM8K, reasoning", "fix": "HumanEvalFix, reasoning"}, "pass": ("1 pass", "2 passes", "3 passes"),
           "n": "{d} answers, {t} tokens"},
    "ru": {"title": "Второй проход средних слоёв снижает потери модели",
           "sub": "Qwen4-35B-A3B q4tp, cortiq loglik: отрицательное лог-правдоподобие на токен её собственных рассуждений; меньше — лучше.",
           "kinds": {"gsm": "GSM8K, рассуждения", "fix": "HumanEvalFix, рассуждения"}, "pass": ("1 проход", "2 прохода", "3 прохода"),
           "n": "{d} ответов, {t} токенов"},
    "zh": {"title": "中间层再走一遍，模型对自己推理的损失更低",
           "sub": "Qwen4-35B-A3B q4tp，cortiq loglik：模型自身推理文本每个 token 的负对数似然；越低越好。",
           "kinds": {"gsm": "GSM8K，推理", "fix": "HumanEvalFix，推理"}, "pass": ("1 遍", "2 遍", "3 遍"),
           "n": "{d} 条回答，{t} 个 token"},
}


def num(lang, v, d):
    s = f"{v:.{d}f}"
    return s.replace(".", ",") if lang == "ru" else s


def thousands(lang, n):
    return f"{n:,}".replace(",", " " if lang != "en" else ",")


def nll_fig(lang, d):
    t = NLL[lang]
    s = Svg(1600, 640)
    head(s, t, t["title"], t["sub"])
    w = ff.pill(s, 50, 158, "CUDA")
    s.text(50 + w + 16, 156, f"{COMMON[lang]['stand']}: {STAND[lang]}", 22, INK, "700")
    kinds = [k for k in ("gsm", "fix") if k in d]
    top = max(max(d[k]["nll"]) for k in kinds) * 1.22
    y0, y1 = 520, 230
    Y = lambda v: y0 + (y1 - y0) * v / top
    gw = 1500 / len(kinds)
    for i, k in enumerate(kinds):
        vals = d[k]["nll"]
        gx = 50 + i * gw + (gw - 3 * 170) / 2
        for j, (v, col) in enumerate(zip(vals, (GREY, BLUE, MUTE))):
            x = gx + j * 170
            s.rect(x, Y(v), 130, y0 - Y(v), col, 6)
            s.text(x + 65, Y(v) - 40 if j else Y(v) - 14, num(lang, v, 3), 24, INK, "700", "middle")
            if j:
                drop = 100 * (v / vals[0] - 1)
                s.text(x + 65, Y(v) - 12, ("−" if drop < 0 else "+") + num(lang, abs(drop), 1) + " %", 21, BLUE if j == 1 else INK2, "700", "middle")
            s.text(x + 65, y0 + 30, t["pass"][j], 19, INK2, "400", "middle")
        s.text(gx + 235, y0 + 70, t["kinds"][k], 24, INK, "700", "middle")
        s.text(gx + 235, y0 + 100, t["n"].format(d=d[k]["docs"], t=thousands(lang, d[k]["tokens"])), 19, INK2, "400", "middle")
    s.line(50, y0, 1550, y0, LINE, 2)
    s.done(f"loop_nll_cuda_{lang}")


if __name__ == "__main__":
    data = json.load(open(sys.argv[1]))
    cf.out = sys.argv[2]
    os.makedirs(cf.out, exist_ok=True)
    panels = [("first", "ttft"), ("dec", "decode")]
    for lang in COMMON:
        nll_fig(lang, data["nll"])
        for bk, key in (("cuda", "serve"), ("vulkan", "serve_vulkan")):
            sv = data.get(key)
            if not sv:
                continue
            title, sub, one, two, plain = SERVE[lang]
            ff.T[lang] = dict(COMMON[lang], sub=sub)
            # one pass is the stock model on the same card and task: thin, under the looped lines; the headline
            # line (two passes with the draft head) is drawn last
            series = [(sv.get("t2_plain", []), MUTE, 2, plain), (sv.get("t1", []), ORANGE, 3, one), (sv["t2"], BLUE, 5, two)]
            ff.fig(lang, bk, title, "loop_serve", [x for x in series if x[0]], panels)
    print("ok")
