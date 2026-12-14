#!/usr/bin/env python3
"""The figures of the Qwen4-35B-A3B Blackwell (NVFP4) page, in English, Russian and Chinese, from the measured numbers.
blackwell_figures.py DATA.json OUT_DIR   (rsvg-convert on PATH)

DATA.json: {"len": [rows], "bars": {"plain"|"mtp"|"dflash": [conversation, json, prose] tok/s}};
a row is {"ctx": prompt tokens, "ttft": s, "decode": tok/s, "vram_gb": peak GB}.
len_cuda_<lang>.png: the file against the prompt's length; drafts_cuda_<lang>.png: three kinds of text, three drafters."""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("flint_figures", os.path.join(HERE, "..", "flint", "card_figures.py"))
ff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ff)
import card_figures as cf  # noqa: E402  (scripts/dory, put on the path by the module above)
from card_figures import BLUE, GREY, INK, INK2, LINE, ORANGE, Svg, head  # noqa: E402

# the axis names a length as the page's text does: 33K for 32 988 tokens
ff.ctx_label = lambda c: f"{c / 1000:.0f}K" if c >= 1000 else str(c)
ff.STAND = {
    "en": "NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), Google Colab",
    "ru": "NVIDIA RTX PRO 6000 Blackwell Server Edition (96 ГБ), Google Colab",
    "zh": "NVIDIA RTX PRO 6000 Blackwell Server Edition（96 GB），Google Colab",
}
T = {
    "en": {"first": "First token, s", "dec": "Decode, tok/s", "mem": "Peak card memory, GB", "ctx": "prompt, tokens", "stand": "Stand", "res": "",
           "len": "Qwen4-35B-A3B on Blackwell: speed by prompt length",
           "lsub": "The nvfp4 file with the DFlash 2 drafter. cortiq serve, a coding task after N tokens of code, 256 new tokens, greedy.",
           "bars": "Qwen4-35B-A3B nvfp4: decode speed by kind of text",
           "bsub": "cortiq serve, one request at a time, up to 1 024 new tokens, greedy, thinking off. Tokens per second.",
           "kind": ["Conversation", "JSON", "Prose"], "who": {"plain": "no drafts", "mtp": "MTP head", "dflash": "DFlash 2"}},
    "ru": {"first": "Первый токен, с", "dec": "Генерация, ток/с", "mem": "Пик памяти карты, ГБ", "ctx": "промпт, токенов", "stand": "Стенд", "res": "",
           "len": "Qwen4-35B-A3B на Blackwell: скорость и длина промпта",
           "lsub": "Файл nvfp4 с черновиком DFlash 2; cortiq serve, задача на код после N токенов кода, 256 новых токенов, greedy",
           "bars": "Qwen4-35B-A3B nvfp4: скорость генерации по видам текста",
           "bsub": "cortiq serve, один запрос за раз, до 1 024 новых токенов, greedy, без размышлений. Токенов в секунду.",
           "kind": ["Разговор", "JSON", "Проза"], "who": {"plain": "без черновика", "mtp": "голова MTP", "dflash": "DFlash 2"}},
    "zh": {"first": "首个 token，秒", "dec": "生成，tok/s", "mem": "显存峰值，GB", "ctx": "提示词，token 数", "stand": "测试平台", "res": "",
           "len": "Blackwell 上的 Qwen4-35B-A3B：速度随提示词长度的变化",
           "lsub": "nvfp4 文件，DFlash 2 草稿器。cortiq serve，N 个代码 token 后的编程任务，256 个 token，贪心。",
           "bars": "Qwen4-35B-A3B nvfp4：不同文本的生成速度",
           "bsub": "cortiq serve，一次一个请求，最多 1 024 个新 token，贪心，关闭思考。单位：tok/s。",
           "kind": ["对话", "JSON", "散文"], "who": {"plain": "无草稿", "mtp": "MTP 头", "dflash": "DFlash 2"}},
}


def bars(lang, data):
    t = T[lang]
    s = Svg(1600, 640)
    head(s, t, t["bars"], t["bsub"])
    w = ff.pill(s, 50, 158, "CUDA")
    s.text(50 + w + 16, 156, f"{t['stand']}: {ff.STAND[lang]}", 22, INK, "700")
    who = [("plain", GREY), ("mtp", ORANGE), ("dflash", BLUE)]
    top = max(max(v) for v in data.values())
    x0, room = 290, 1150
    for i, kind in enumerate(t["kind"]):
        y = 206 + i * 142
        s.text(50, y + 66, kind, 25, INK, "700")
        for j, (k, col) in enumerate(who):
            v, yy = data[k][i], y + j * 40
            s.rect(x0, yy, room * v / top, 34, col, 4)
            s.text(x0 + room * v / top + 12, yy + 24, f"{v:.0f}  {t['who'][k]}", 20, INK if k == "dflash" else INK2, "700" if k == "dflash" else "400")
        s.line(x0, y - 6, x0, y + 120, LINE, 2)
    s.done(f"drafts_cuda_{lang}")


if __name__ == "__main__":
    d = json.load(open(sys.argv[1]))
    cf.out = sys.argv[2]
    os.makedirs(cf.out, exist_ok=True)
    for lang, t in T.items():
        ff.T[lang] = dict(t, sub=t["lsub"])
        ff.fig(lang, "cuda", t["len"], "len", [(d["len"], BLUE, 5, "")], [("first", "ttft"), ("dec", "decode"), ("mem", "vram_gb")])
        bars(lang, d["bars"])
    print("ok")
