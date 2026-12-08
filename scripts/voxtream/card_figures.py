#!/usr/bin/env python3
"""The figures of the VoXtream3-cmf page, in English, Russian and Chinese, from the measured numbers.
card_figures.py OUT_DIR   (rsvg-convert on PATH)

speed_<lang>.png: real-time factor on a 4-core CPU without a GPU (Google Colab, AMD EPYC 7B12), cortiq against the
release's own CPU (llama.cpp GGUF q8_0) and PyTorch paths, 4 threads and 1 thread.
accuracy_<lang>.png: teacher-forced agreement with the PyTorch float32 model, cortiq q8_2f on the CPU against the
release's PyTorch bf16 path on CUDA."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dory"))
import card_figures as cf  # scripts/dory: the SVG writer every card figure shares
from card_figures import Svg, INK, INK2, LINE, BLUE, GREY, MUTE, head

# Colab CPU runtime, AMD EPYC 7B12 (Zen 2), 4 cores / 8 threads, AVX2; one sentence of 4.3-4.7 s, en and ru,
# two rounds; the model loaded; time from the text (and the recording) to the last sample. Means of the runs.
SPEED = {
    "t4": [("vf", 1.68, BLUE), ("rec", 1.01, BLUE), ("gguf", 0.53, GREY), ("torch", 0.14, GREY)],
    "t1": [("vf", 0.65, BLUE), ("rec", 0.41, BLUE), ("gguf", 0.35, GREY)],
}
# Teacher forcing along a PyTorch float32 run: every step starts from the reference's state.
ACC = {
    "miss": {"en": (4.1, 7.6), "ru": (7.7, 10.4)},  # % of the acoustic codes a1-a3 that differ from float32's
    "err": {"en": (4.15, 7.28), "ru": (4.77, 6.70)},  # relative error of the latent, %
}

T = {
    "en": {
        "sp_t": "Faster than real time on four CPU cores",
        "sp_sub": "VoXtream3, one sentence (4.3–4.7 s of speech, English and Russian), the model loaded; above 1× is faster than real time.",
        "stand": "Stand: Google Colab CPU, AMD EPYC 7B12 (Zen 2), 4 cores, AVX2, no GPU",
        "t4": "4 threads", "t1": "1 thread", "rt": "real time",
        "vf": "cortiq, saved voice (--voice-file)", "rec": "cortiq, voice from the recording",
        "gguf": "release, llama.cpp GGUF q8_0", "torch": "release, PyTorch f32",
        "ac_t": "Closer to the float32 model than the release on a GPU",
        "ac_sub": "Each step starts from the PyTorch float32 run's state (teacher forcing); one English sentence (57 frames), one Russian (61).",
        "ac_stand": "Stand: cortiq q8_2f on the CPU (Intel i9-11900K); the release's PyTorch bf16 on CUDA (RTX 3060)",
        "miss": "Acoustic codes that differ from float32's, %", "err": "Error of the latent vs float32, %",
        "ours": "cortiq q8_2f, CPU", "gpu": "release, PyTorch bf16, CUDA", "en": "English", "ru": "Russian",
        "better_hi": "higher is better", "better_lo": "lower is better",
    },
    "ru": {
        "sp_t": "Быстрее реального времени на четырёх ядрах CPU",
        "sp_sub": "VoXtream3, одна фраза (4,3–4,7 с речи, английский и русский), модель загружена; больше 1× — быстрее реального времени.",
        "stand": "Стенд: Google Colab CPU, AMD EPYC 7B12 (Zen 2), 4 ядра, AVX2, без GPU",
        "t4": "4 потока", "t1": "1 поток", "rt": "реальное время",
        "vf": "cortiq, сохранённый голос (--voice-file)", "rec": "cortiq, голос из записи",
        "gguf": "релиз, llama.cpp GGUF q8_0", "torch": "релиз, PyTorch f32",
        "ac_t": "Ближе к float32-модели, чем релиз на GPU",
        "ac_sub": "Каждый шаг начинается с состояния прогона PyTorch float32 (teacher forcing); английская фраза (57 кадров), русская (61).",
        "ac_stand": "Стенд: cortiq q8_2f на CPU (Intel i9-11900K); PyTorch bf16 релиза на CUDA (RTX 3060)",
        "miss": "Акустические коды не как у float32, %", "err": "Ошибка латента против float32, %",
        "ours": "cortiq q8_2f, CPU", "gpu": "релиз, PyTorch bf16, CUDA", "en": "Английский", "ru": "Русский",
        "better_hi": "больше — лучше", "better_lo": "меньше — лучше",
    },
    "zh": {
        "sp_t": "四核 CPU 上快于实时",
        "sp_sub": "VoXtream3，一句话（4.3–4.7 秒语音，英语和俄语），模型已加载；大于 1× 即快于实时。",
        "stand": "测试平台：Google Colab CPU，AMD EPYC 7B12（Zen 2），4 核，AVX2，无 GPU",
        "t4": "4 线程", "t1": "1 线程", "rt": "实时",
        "vf": "cortiq，已保存的音色（--voice-file）", "rec": "cortiq，从录音提取音色",
        "gguf": "原版，llama.cpp GGUF q8_0", "torch": "原版，PyTorch f32",
        "ac_t": "比 GPU 上的原版更接近 float32 模型",
        "ac_sub": "每一步都从 PyTorch float32 运行的状态开始（teacher forcing）；英语一句（57 帧），俄语一句（61 帧）。",
        "ac_stand": "测试平台：cortiq q8_2f 在 CPU（Intel i9-11900K）；原版 PyTorch bf16 在 CUDA（RTX 3060）",
        "miss": "与 float32 不同的声学码，%", "err": "潜变量相对 float32 的误差，%",
        "ours": "cortiq q8_2f，CPU", "gpu": "原版，PyTorch bf16，CUDA", "en": "英语", "ru": "俄语",
        "better_hi": "越高越好", "better_lo": "越低越好",
    },
}


def num(lang, v, d=2):
    s = f"{v:.{d}f}"
    return s.replace(".", ",") if lang == "ru" else s


def speed(lang):
    t = T[lang]
    s = Svg(1600, 700)
    head(s, t, t["sp_t"], t["sp_sub"])
    s.text(50, 158, t["stand"], 22, INK, "700")
    top = 2.0
    x0, x1 = 560, 1500
    sx = lambda v: x0 + (x1 - x0) * v / top
    y = 230
    for key in ("t4", "t1"):
        s.text(50, y, t[key], 25, INK, "700")
        y += 22
        rows = SPEED[key]
        y_top = y
        for name, v, col in rows:
            s.text(x0 - 16, y + 30, t[name], 22, INK if col == BLUE else INK2, "700" if col == BLUE else "400", "end")
            s.rect(x0, y + 8, sx(v) - x0, 34, col, 6)
            s.text(sx(v) + 12, y + 33, f"{num(lang, v)}×", 22, BLUE if col == BLUE else INK2, "700" if col == BLUE else "400")
            y += 52
        s.line(sx(1.0), y_top - 4, sx(1.0), y + 2, MUTE, 2, "6 6")
        s.text(sx(1.0) + 8, y_top + 2, t["rt"], 18, MUTE)
        y += 40
    s.done(f"speed_{lang}")


def accuracy(lang):
    t = T[lang]
    s = Svg(1600, 640)
    head(s, t, t["ac_t"], t["ac_sub"])
    s.text(50, 158, t["ac_stand"], 22, INK, "700")
    # legend
    s.rect(50, 186, 26, 26, BLUE, 5)
    s.text(86, 207, t["ours"], 22, INK, "700")
    s.rect(420, 186, 26, 26, GREY, 5)
    s.text(456, 207, t["gpu"], 22, INK2)
    panels = [("miss", 12.0, 1, "better_lo"), ("err", 8.0, 2, "better_lo")]
    pw, gap = 700, 100
    for pi, (key, top, d, note) in enumerate(panels):
        x0 = 50 + pi * (pw + gap)
        y0, y1 = 590, 300
        s.text(x0, 262, t[key], 24, INK, "700")
        s.text(x0, 288, t[note], 19, MUTE)
        s.line(x0, y0, x0 + pw, y0, LINE, 2)
        for li, lg in enumerate(("en", "ru")):
            ours, gpu = ACC[key][lg]
            gx = x0 + 60 + li * 330
            for bi, (v, col) in enumerate(((ours, BLUE), (gpu, GREY))):
                bx = gx + bi * 120
                h = (y0 - y1) * v / top
                s.rect(bx, y0 - h, 100, h, col, 6)
                s.text(bx + 50, y0 - h - 10, num(lang, v, d), 22, BLUE if col == BLUE else INK2, "700" if col == BLUE else "400", "middle")
            s.text(gx + 110, y0 + 32, t[lg], 21, INK2, "400", "middle")
    s.done(f"accuracy_{lang}")


if __name__ == "__main__":
    cf.out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(cf.out, exist_ok=True)
    for lang in ("en", "ru", "zh"):
        speed(lang)
        accuracy(lang)
