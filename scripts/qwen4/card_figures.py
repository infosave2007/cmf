#!/usr/bin/env python3
"""The figures of the Qwen4-35B-A3B CMF page, in English, Russian and Chinese, from the measured numbers.
card_figures.py FILES.json CARDS.json OUT_DIR   (rsvg-convert on PATH; both JSON files from st_rows.py)

FILES.json: {"cuda"|"vulkan": {"q2tp": [rows], "q4tp": [rows], "nb": [rows] (Qwen3.6-35B-A3B q4tp, optional)}}; CARDS.json: {"cuda"|"vulkan": {"24"|"12"|"8"|"6":
[rows]}} (the card's size in GB). A row: {"ctx": prompt tokens, "ttft": s, "decode": tok/s, "vram_gb": peak GB}.
files_<backend>_<lang>.png: both files against the prompt's length on the whole card;
cards_<backend>_<lang>.png: q2tp on the whole card and on smaller ones.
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
from card_figures import AQUA, BLUE, MUTE, ORANGE  # noqa: E402

ff.STAND = {
    "en": "NVIDIA L4 (24 GB), Google Colab",
    "ru": "NVIDIA L4 (24 ГБ), Google Colab",
    "zh": "NVIDIA L4（24 GB），Google Colab",
}
COMMON = {
    "en": {"first": "First token, s", "dec": "Decode, tok/s", "mem": "Peak card memory, GB", "ctx": "prompt, tokens", "stand": "Stand", "res": ""},
    "ru": {"first": "Первый токен, с", "dec": "Генерация, ток/с", "mem": "Пик памяти карты, ГБ", "ctx": "промпт, токенов", "stand": "Стенд", "res": ""},
    "zh": {"first": "首个 token，秒", "dec": "生成，tok/s", "mem": "显存峰值，GB", "ctx": "提示词，token 数", "stand": "测试平台", "res": ""},
}
FILES = {
    "en": ("Qwen4-35B-A3B: speed against the prompt's length",
           "q2tp and q4tp files; gray: Qwen3.6-35B-A3B q4tp on the same card. cortiq serve, a writing task after N tokens of code, 256 tokens, greedy, MTP on."),
    "ru": ("Qwen4-35B-A3B: скорость в зависимости от длины промпта",
           "q2tp и q4tp, серым — Qwen3.6-35B-A3B q4tp; cortiq serve, письмо после N токенов кода, 256 токенов, greedy, MTP"),
    "zh": ("Qwen4-35B-A3B：速度随提示词长度的变化",
           "q2tp 与 q4tp；灰线：Qwen3.6-35B-A3B q4tp。cortiq serve，N 个代码 token 后的写作任务，256 个 token，贪心，MTP 开启。"),
}
CARDS = {
    "en": ("Qwen4-35B-A3B q2tp on smaller cards",
           "The same L4 with the rest of its memory held, as on a smaller card; the experts that do not fit stay in RAM."),
    "ru": ("Qwen4-35B-A3B q2tp на картах поменьше",
           "Та же L4, остаток памяти занят, как на карте поменьше; эксперты, что не поместились, остаются в ОЗУ."),
    "zh": ("Qwen4-35B-A3B q2tp 在更小的显卡上",
           "同一块 L4，其余显存被占用，模拟更小的显卡；放不下的专家留在内存中。"),
}
GB = {"en": "GB", "ru": "ГБ", "zh": "GB"}


def snap(rows, ref):
    """Rows whose prompt is within 2 % of a reference row's (a token or two more or less from the chat template, or
    another tokenizer's count) take that row's length, so the lines end together and are named at the right."""
    at = sorted({r["ctx"] for r in ref})
    for r in rows:
        if at:
            near = min(at, key=lambda c: abs(c - r["ctx"]))
            if abs(near - r["ctx"]) <= 0.02 * near:
                r["ctx"] = near
NB = {"en": "Qwen3.6", "ru": "Qwen3.6", "zh": "Qwen3.6"}

if __name__ == "__main__":
    files, cards = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    cf.out = sys.argv[3]
    os.makedirs(cf.out, exist_ok=True)
    panels = [("first", "ttft"), ("dec", "decode"), ("mem", "vram_gb")]
    for lang in COMMON:
        for bk, d in files.items():
            ff.T[lang] = dict(COMMON[lang], sub=FILES[lang][1])
            # the neighbour model on the same card, engine and task: thin and gray, under ours; its prompts are a
            # few tokens shorter (another tokenizer), so its rows sit at our lengths when within 2 %
            for k in ("nb", "q4tp"):
                snap(d.get(k, []), d["q2tp"])
            series = [(d.get("nb", []), MUTE, 2, NB[lang]), (d.get("q4tp", []), ORANGE, 3, "q4tp"), (d["q2tp"], BLUE, 5, "q2tp")]
            ff.fig(lang, bk, FILES[lang][0], "files", [s for s in series if s[0]], panels)
        for bk, d in cards.items():
            ff.T[lang] = dict(COMMON[lang], sub=CARDS[lang][1])
            # the whole card is the headline line, drawn last
            look = {"6": (MUTE, 3), "8": (AQUA, 3), "12": (ORANGE, 3), "24": (BLUE, 5)}
            # the smaller cards were measured up to ~5K tokens: the whole card's line stops there too, so every line
            # is named at the right end (its 17K point is in the files figure)
            far = max((r["ctx"] for k in ("6", "8", "12") for r in d.get(k, [])), default=None)
            cut = {k: [r for r in d[k] if far is None or r["ctx"] <= far * 1.02] for k in d}
            for k in ("6", "8", "12"):
                snap(cut.get(k, []), cut.get("24", []))
            series = [(cut[k], look[k][0], look[k][1], f"{k} {GB[lang]}") for k in ("6", "8", "12", "24") if cut.get(k)]
            ff.fig(lang, bk, CARDS[lang][0], "cards", series, panels)
    print("ok")
