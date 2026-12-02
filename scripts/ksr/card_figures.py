#!/usr/bin/env python3
"""The figures of the Kandinsky-ImageSR-2.0-Prune-2.7B page, in English, Russian and Chinese.

    card_figures.py DATA.json OUT_DIR   (rsvg-convert on PATH)

DATA.json (card_data.py): {"speed": {stand: {series: [rows]}}}, a row {"side": the output's side in pixels, "time": seconds, "mem_gb": peak}.
One figure a stand, speed_<stand>_<lang>.png: the time, the time a megapixel of the output and the peak memory against
the output's size. Each line is named at its end.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dory"))
import card_figures as cf  # scripts/dory: the SVG writer every card figure shares
from card_figures import Svg, INK, INK2, LINE, BLUE, ORANGE, TINT, head

L4 = {"en": "NVIDIA L4 (24 GB), Google Colab, 12 vCPU", "ru": "NVIDIA L4 (24 ГБ), Google Colab, 12 vCPU", "zh": "NVIDIA L4（24 GB），Google Colab，12 vCPU"}
STAND = {
    "cuda": L4,
    "vulkan": L4,
    "cpu": {"en": "Intel Xeon 2.2 GHz, 12 vCPU (the L4 instance's host), no GPU", "ru": "Intel Xeon 2,2 ГГц, 12 vCPU (хост инстанса с L4), без GPU", "zh": "Intel Xeon 2.2 GHz，12 vCPU（L4 实例的主机），不使用 GPU"},
    "metal": {"en": "MacBook Air M4 (24 GB), fanless", "ru": "MacBook Air M4 (24 ГБ), без вентилятора", "zh": "MacBook Air M4（24 GB），无风扇"},
    "cpu_m4": {"en": "MacBook Air M4 (24 GB), fanless, CPU only", "ru": "MacBook Air M4 (24 ГБ), без вентилятора, только CPU", "zh": "MacBook Air M4（24 GB），无风扇，仅 CPU"},
}
BACKEND = {"cuda": "CUDA", "vulkan": "Vulkan", "metal": "Metal", "cpu": "CPU", "cpu_m4": "CPU"}
SERIES = [("ref", "PyTorch bf16", ORANGE, 3), ("q8", "cortiq q8_2f", BLUE, 5)]
T = {
    "en": {"title": "Upscaling x4: speed and memory against the output's size",
           "sub": "Kandinsky-ImageSR-2.0-Prune-2.7B q8_2f, cortiq upscale --scale 4, tiles of 1024 px with 25 % overlap, second pass in one process.",
           "sub1": "Kandinsky-ImageSR-2.0-Prune-2.7B q8_2f, cortiq upscale --scale 4, tiles of 1024 px with 25 % overlap, one pass.",
           "time": "Time, s", "mp": "Seconds a megapixel", "mem": "Peak card memory, GB", "rss": "Peak process memory, GB", "axis": "output side, px", "stand": "Stand"},
    "ru": {"title": "Увеличение в 4 раза: скорость и память по размеру результата",
           "sub": "Kandinsky-ImageSR-2.0-Prune-2.7B q8_2f, cortiq upscale --scale 4, плитки 1024 px с перекрытием 25 %, второй проход в одном процессе.",
           "sub1": "Kandinsky-ImageSR-2.0-Prune-2.7B q8_2f, cortiq upscale --scale 4, плитки 1024 px с перекрытием 25 %, один проход.",
           "time": "Время, с", "mp": "Секунд на мегапиксель", "mem": "Пик памяти карты, ГБ", "rss": "Пик памяти процесса, ГБ", "axis": "сторона результата, px", "stand": "Стенд"},
    "zh": {"title": "4 倍放大：速度与显存随输出尺寸的变化",
           "sub": "Kandinsky-ImageSR-2.0-Prune-2.7B q8_2f，cortiq upscale --scale 4，1024 px 图块，重叠 25 %，同一进程内的第二遍。",
           "sub1": "Kandinsky-ImageSR-2.0-Prune-2.7B q8_2f，cortiq upscale --scale 4，1024 px 图块，重叠 25 %，单遍。",
           "time": "时间，秒", "mp": "每百万像素秒数", "mem": "显存峰值，GB", "rss": "进程内存峰值，GB", "axis": "输出边长，px", "stand": "测试平台"},
}


def num(lang, v):
    s = f"{v:.{0 if v >= 100 else 1 if v >= 10 else 2}f}"
    return s.replace(".", ",") if lang == "ru" else s


def pill(s, x, y, text):
    w = 18 + 13 * len(text)
    s.rect(x, y - 28, w, 38, TINT, 19, BLUE)
    s.text(x + w / 2, y - 2, text, 21, BLUE, "700", "middle")
    return w


def fig(lang, stand, d):
    t = T[lang]
    series = [(d[k], col, sw, label) for k, label, col, sw in SERIES if d.get(k)]
    if not series:
        return
    for rows, *_ in series:
        for r in rows:
            r["mp"] = r["time"] / (r["side"] ** 2 / 1e6)
    mem = "rss" if stand.startswith("cpu") or stand == "metal" else "mem"
    panels = [("time", "time", True), ("mp", "mp", False), (mem, "mem_gb", False)]
    s = Svg(1600, 700)
    head(s, t, t["title"], t["sub1"] if stand.startswith("cpu") else t["sub"])
    w = pill(s, 50, 158, BACKEND[stand])
    s.text(50 + w + 16, 156, f"{t['stand']}: {STAND[stand][lang]}", 22, INK, "700")
    sides = sorted({r["side"] for rows, *_ in series for r in rows})
    gap = 40
    pw = (1500 - gap * 2) / 3
    for pi, (tkey, key, log) in enumerate(panels):
        x0 = 50 + pi * (pw + gap)
        x1 = x0 + pw
        y0, y1 = 580, 250
        s.text(x0, 222, t[tkey], 25, INK, "700")
        vals = [r[key] for rows, *_ in series for r in rows if r.get(key)]
        xr = x1 - 160
        X = lambda c: x0 + 55 + (xr - x0 - 55) * sides.index(c) / max(len(sides) - 1, 1)
        if log:
            lo, hi = math.floor(math.log10(min(vals))), math.ceil(math.log10(max(vals) * 1.05))
            Y = lambda v: y0 + (y1 - y0) * (math.log10(v) - lo) / (hi - lo)
            for e in range(lo, hi + 1):
                s.line(x0 + 30, Y(10**e), xr + 12, Y(10**e), LINE, 1.5)
                s.text(x0 + 22, Y(10**e) + 7, f"{10**e:g}".replace(".", "," if lang == "ru" else "."), 18, INK2, "400", "end")
        else:
            top = max(vals) * 1.2
            base = 10 ** math.floor(math.log10(top / 4))
            step = next(base * m for m in (1, 2, 5, 10) if top / (base * m) <= 8)
            Y = lambda v: y0 + (y1 - y0) * v / top
            v = 0
            while v <= top:
                s.line(x0 + 30, Y(v), xr + 12, Y(v), LINE, 1.5)
                s.text(x0 + 22, Y(v) + 7, f"{v:g}".replace(".", "," if lang == "ru" else "."), 18, INK2, "400", "end")
                v = round(v + step, 6)
        for c in sides:
            s.text(X(c), y0 + 30, str(c), 17, INK2, "400", "middle")
        s.text((x0 + 55 + xr) / 2, y0 + 60, t["axis"], 18, INK2, "400", "middle")
        ends = []
        for rows, col, sw, label in series:
            pts = [(X(r["side"]), Y(r[key]), r[key]) for r in rows if r.get(key)]
            if not pts:
                continue
            s.path("M " + " L ".join(f"{p[0]:.1f} {p[1]:.1f}" for p in pts), col, sw)
            for p in pts:
                s.dot(p[0], p[1], 7 if sw > 3 else 6, col)
            ends.append([pts[-1], col, label])
        ends.sort(key=lambda e: e[0][1])
        ys = [e[0][1] + 6 for e in ends]
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < 46:
                mid = (ys[i] + ys[i - 1]) / 2
                ys[i - 1], ys[i] = mid - 23, mid + 23
        for (last, col, label), y in zip(ends, ys):
            c = INK if col == BLUE else INK2
            s.text(last[0] + 14, y - 8, label, 17, c, "700", "start")
            s.text(last[0] + 14, y + 14, num(lang, last[2]), 18, c, "700", "start")
    s.done(f"speed_{stand}_{lang}")


if __name__ == "__main__":
    data = json.load(open(sys.argv[1]))["speed"]
    cf.out = sys.argv[2]
    os.makedirs(cf.out, exist_ok=True)
    for lang in T:
        for stand, d in data.items():
            if stand in STAND:
                fig(lang, stand, d)
    print("ok")
