#!/usr/bin/env python3
"""The page of infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf (English, Russian, Chinese) from the measured numbers:
card_text.py DATA.json > README.md

DATA.json: {"speed": card_figures' data, "quality": metrics.py's output, "files": {tag: bytes}}."""
import json, sys

D = json.load(open(sys.argv[1]))
S, Q, F = D["speed"], D["quality"], D["files"]
REPO = "infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf"
URL = f"https://huggingface.co/{REPO}/resolve/main/assets"
Q8 = "Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf"
Q4 = "Kandinsky-ImageSR-2.0-Prune-2.7B-q4tp.cmf"


def n(v, lang="en", d=None):
    if v is None:
        return "—"
    s = f"{v:.{d if d is not None else 0 if v >= 100 else 1 if v >= 10 else 2}f}"
    return s.replace(".", ",") if lang == "ru" else s


def row(stand, series, side):
    return next((r for r in S.get(stand, {}).get(series, []) if r["side"] == side), None)


def m(name, ref, key):
    return Q[name]["mean"].get(ref, {}).get(key)


BACK = {
    "cuda": {"en": "CUDA · NVIDIA L4", "ru": "CUDA · NVIDIA L4", "zh": "CUDA · NVIDIA L4"},
    "vulkan": {"en": "Vulkan · NVIDIA L4", "ru": "Vulkan · NVIDIA L4", "zh": "Vulkan · NVIDIA L4"},
    "metal": {"en": "Metal · MacBook Air M4", "ru": "Metal · MacBook Air M4", "zh": "Metal · MacBook Air M4"},
    "cpu_m4": {"en": "CPU · MacBook Air M4", "ru": "CPU · MacBook Air M4", "zh": "CPU · MacBook Air M4"},
    "cpu": {"en": "CPU · Xeon, 12 vCPU", "ru": "CPU · Xeon, 12 vCPU", "zh": "CPU · Xeon，12 vCPU"},
}
STANDS = {
    "cuda": {
        "en": "NVIDIA L4 (24 GB), Google Colab (12 vCPU), the CUDA backend (`CMF_GPU=cuda`). The encoder, the transformer and the decoder run on the card; the host resizes and blends the tiles. The reference: the model repository's own `ksr_torch.py` with diffusers' VAE, PyTorch, bfloat16, on the same card and pictures.",
        "ru": "NVIDIA L4 (24 ГБ), Google Colab (12 vCPU), бэкенд CUDA (`CMF_GPU=cuda`). Кодировщик, трансформер и декодер идут на карте; хост масштабирует и склеивает плитки. Эталон: `ksr_torch.py` из репозитория модели с VAE из diffusers, PyTorch, bfloat16, на той же карте и тех же картинках.",
        "zh": "NVIDIA L4（24 GB），Google Colab（12 vCPU），CUDA 后端（`CMF_GPU=cuda`）。编码器、Transformer 与解码器都在显卡上运行；主机负责缩放与拼接图块。参考：模型仓库自带的 `ksr_torch.py` 加 diffusers 的 VAE，PyTorch，bfloat16，同一张卡、同样的图片。",
    },
    "vulkan": {
        "en": "the same NVIDIA L4 (24 GB), over Vulkan (the default backend off macOS).",
        "ru": "та же NVIDIA L4 (24 ГБ), через Vulkan (бэкенд по умолчанию вне macOS).",
        "zh": "同一张 NVIDIA L4（24 GB），使用 Vulkan（macOS 以外的默认后端）。",
    },
    "metal": {
        "en": "MacBook Air M4 (24 GB), fanless, Metal (the default backend on macOS); a tile takes 14–18 s as the chassis warms up. Memory is the process's (the Mac's memory is shared with the GPU).",
        "ru": "MacBook Air M4 (24 ГБ), без вентилятора, Metal (бэкенд по умолчанию на macOS); плитка занимает 14–18 с по мере нагрева корпуса. Память — процесса (у мака она общая с GPU).",
        "zh": "MacBook Air M4（24 GB），无风扇，Metal（macOS 的默认后端）；随机身升温每个图块 14–18 秒。内存为进程内存（Mac 的内存与 GPU 共享）。",
    },
    "cpu_m4": {
        "en": "MacBook Air M4 (24 GB), fanless, CPU only (`CMF_GPU=0`), one pass.",
        "ru": "MacBook Air M4 (24 ГБ), без вентилятора, только CPU (`CMF_GPU=0`), один проход.",
        "zh": "MacBook Air M4（24 GB），无风扇，仅 CPU（`CMF_GPU=0`），单遍。",
    },
    "cpu": {
        "en": "the L4 instance's host, Intel Xeon 2.2 GHz (Cascade Lake), 12 vCPU, no GPU (`CMF_GPU=0`), one pass. With AVX-512 VNNI the transformer's eight-bit products run as int8 × int8 (43.8–46.0 dB PSNR from the CUDA picture; `CMF_KSR_INT8=0` keeps the float products).",
        "ru": "хост инстанса с L4, Intel Xeon 2,2 ГГц (Cascade Lake), 12 vCPU, без GPU (`CMF_GPU=0`), один проход. При AVX-512 VNNI восьмибитные произведения трансформера идут как int8 × int8 (43,8–46,0 дБ PSNR к картинке CUDA; `CMF_KSR_INT8=0` оставляет float).",
        "zh": "L4 实例的主机，Intel Xeon 2.2 GHz（Cascade Lake），12 vCPU，不使用 GPU（`CMF_GPU=0`），单遍。在支持 AVX-512 VNNI 时，Transformer 的 8 位乘积以 int8 × int8 运行（与 CUDA 图片相差 43.8–46.0 dB PSNR；`CMF_KSR_INT8=0` 保留浮点乘积）。",
    },
}
W = {
    "en": {"out": "output (x4)", "tiles": "tiles", "time": "time, s", "ref": "PyTorch bf16, s", "mem": "peak card memory, GB", "rss": "peak process memory, GB", "refmem": "PyTorch, GB", "stand": "Stand", "alt": "Speed and memory", "cpu1": "one pass, the model loaded"},
    "ru": {"out": "результат (x4)", "tiles": "плиток", "time": "время, с", "ref": "PyTorch bf16, с", "mem": "пик памяти карты, ГБ", "rss": "пик памяти процесса, ГБ", "refmem": "PyTorch, ГБ", "stand": "Стенд", "alt": "Скорость и память", "cpu1": "один проход, модель загружена"},
    "zh": {"out": "输出（x4）", "tiles": "图块", "time": "时间，秒", "ref": "PyTorch bf16，秒", "mem": "显存峰值，GB", "rss": "进程内存峰值，GB", "refmem": "PyTorch，GB", "stand": "测试平台", "alt": "速度与内存", "cpu1": "单遍，模型已加载"},
}


def section(stand, lang):
    d = S.get(stand, {}).get("q8")
    if not d:
        return ""
    w = W[lang]
    ref = {r["side"]: r for r in S[stand].get("ref", [])}
    memh = w["mem"] if stand in ("cuda", "vulkan") else w["rss"]
    out = [f"### {BACK[stand][lang]}", "", f"{w['stand']}: {STANDS[stand][lang]}", "",
           f"![{w['alt']} · {BACK[stand][lang]}]({URL}/speed_{stand}_{lang}.png)", ""]
    hdr = [w["out"], w["tiles"], w["time"]] + ([w["ref"]] if ref else []) + [memh] + ([w["refmem"]] if ref else [])
    out += ["| " + " | ".join(hdr) + " |", "|" + "---:|" * len(hdr)]
    for r in d:
        c = [f"{r['side']} × {r['side']}", str(r["tiles"]), n(r["time"], lang)]
        if ref:
            c.append(n(ref.get(r["side"], {}).get("time"), lang))
        c.append(n(r["mem_gb"], lang, 1))
        if ref:
            c.append(n(ref.get(r["side"], {}).get("mem_gb"), lang, 1))
        out.append("| " + " | ".join(c) + " |")
    return "\n".join(out) + "\n\n"


def perf(lang):
    return "".join(section(s, lang) for s in ("cuda", "vulkan", "metal", "cpu_m4", "cpu"))


def qrow(name, label, lang):
    r = Q.get(name)
    if not r:
        return ""
    g = lambda ref, k, d: n(m(name, ref, k), lang, d)
    ref = ["—"] * 3 if name == "f32" else [g("ref", "psnr", 2), g("ref", "ssim", 4), g("ref", "lpips", 4)]
    return f"| {label} | {' | '.join(ref)} | {g('gt', 'psnr', 2)} | {g('gt', 'ssim', 4)} | {g('gt', 'lpips', 4)} |\n"


def qtable(lang):
    h = {
        "en": ("file", "PSNR to f32, dB", "SSIM to f32", "LPIPS to f32", "PSNR to the original, dB", "SSIM", "LPIPS"),
        "ru": ("файл", "PSNR к f32, дБ", "SSIM к f32", "LPIPS к f32", "PSNR к оригиналу, дБ", "SSIM", "LPIPS"),
        "zh": ("文件", "对 f32 的 PSNR，dB", "对 f32 的 SSIM", "对 f32 的 LPIPS", "对原图的 PSNR，dB", "SSIM", "LPIPS"),
    }[lang]
    lab = {
        "en": ("`q8_2f` (default)", "`q4tp`", "PyTorch, bfloat16 (the release's mode)", "PyTorch, float32 (the reference)"),
        "ru": ("`q8_2f` (по умолчанию)", "`q4tp`", "PyTorch, bfloat16 (режим релиза)", "PyTorch, float32 (эталон)"),
        "zh": ("`q8_2f`（默认）", "`q4tp`", "PyTorch，bfloat16（发布模式）", "PyTorch，float32（参考）"),
    }[lang]
    out = "| " + " | ".join(h) + " |\n|---|" + "---:|" * 6 + "\n"
    out += qrow("q8", lab[0], lang)
    if D.get("publish_q4"):
        out += qrow("q4", lab[1], lang)
    return out + qrow("bf16", lab[2], lang) + qrow("f32", lab[3], lang)


def files(lang):
    h = {"en": ("file", "weights", "size"), "ru": ("файл", "веса", "размер"), "zh": ("文件", "权重", "大小")}[lang]
    d = {"en": ("8-bit, **default**", "4-bit"), "ru": ("8 бит, **по умолчанию**", "4 бита"), "zh": ("8 位，**默认**", "4 位")}[lang]
    gb = {"en": "GB", "ru": "ГБ", "zh": "GB"}[lang]
    out = "| " + " | ".join(h) + " |\n|---|---|---:|\n"
    out += f"| `{Q8}` | {d[0]} | {n(F['q8'] / 1e9, lang, 2)} {gb} |\n"
    if D.get("publish_q4"):
        out += f"| `{Q4}` | {d[1]} | {n(F['q4'] / 1e9, lang, 2)} {gb} |\n"
    return out


EX = [("portrait_freckles", "fox_grass"), ("spiderweb_dew", "storefront_sign"), ("watercolor_castle", "kingfisher")]


def examples(lang):
    cap = {
        "en": "512 px inputs of the model repository's test scenes, ×4 with the 8-bit file on CUDA, 1:1 crops of the 2048 px result. In each pair: the input enlarged bicubically on the left, `cortiq upscale` on the right.",
        "ru": "Входы 512 px из тестовых сцен репозитория модели, ×4 8-битным файлом на CUDA, фрагменты результата 2048 px в масштабе 1:1. В каждой паре слева — бикубическое увеличение входа, справа — `cortiq upscale`.",
        "zh": "模型仓库测试场景的 512 px 输入，使用 8 位文件在 CUDA 上放大 4 倍，2048 px 结果的 1:1 裁切。每一对：左为输入的双三次放大，右为 `cortiq upscale`。",
    }[lang]
    out = cap + "\n\n"
    for row in EX:
        for n_ in row:
            out += f"![{n_.replace('_', ' ')}]({URL}/example_{n_}.jpg)\n\n"
    return out


C = {k: row("cuda", "q8", k) for k in (1024, 2048, 4096, 8192)}
R = {k: row("cuda", "ref", k) for k in (1024, 2048, 4096, 8192)}
V, M = row("vulkan", "q8", 2048), row("metal", "q8", 2048)
NS = Q["q8"]["n"]
pq, pb = m("q8", "ref", "psnr"), m("bf16", "ref", "psnr")

print(f"""---
license: mit
library_name: cortiq
base_model: lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B
base_model_relation: quantized
pipeline_tag: image-to-image
tags:
  - cmf
  - cortiq
  - quantized
  - super-resolution
  - image-upscaling
  - image-restoration
  - kandinsky
  - one-step-diffusion
  - cuda
  - vulkan
  - metal
---

# Kandinsky-ImageSR-2.0-Prune-2.7B — CMF

[Kandinsky-ImageSR-2.0-Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B) is kandinskylab's one-step
image upscaler, pruned and healed by lvladikov: it enlarges a picture ×2 or ×4, or enhances it at its own size (×1), one
transformer pass a tile, with no prompt, no noise and no seed. Here it is packaged with FLUX.1's autoencoder as a single
[CMF](https://github.com/infosave2007/cmf) file for `cortiq`, a Rust inference engine with no Python and no ML framework: NVIDIA
GPUs through CUDA or Vulkan, Apple silicon through Metal, and the CPU. Measured:

- **NVIDIA L4 (24 GB), CUDA:** 512 → 2048 px (9 tiles) in {n(C[2048]['time'])} s and 2048 → 8192 px (121 tiles) in {n(C[8192]['time'])} s; the authors' PyTorch code in bfloat16 on the same card takes {n(R[2048]['time'])} s and {n(R[8192]['time'])} s.
- **Memory:** {n(C[2048]['mem_gb'], d=1)} GB of the card at any output size, against {n(R[2048]['mem_gb'], d=1)} GB for PyTorch; the file is {n(F['q8'] / 1e9, d=2)} GB, autoencoder included, against 4.26 GB for the transformer alone.
- **Closer to float32 than the release's own mode:** the 8-bit file's pictures are {n(pq, d=1)} dB PSNR from the float32 reference, the bfloat16 reference's {n(pb, d=1)} dB ({NS} test scenes, ×4).
- **The same card over Vulkan:** 512 → 2048 px in {n(V['time'])} s. **MacBook Air M4, Metal:** {n(M['time'])} s.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文文档)

## Quick start

```bash
cargo install --locked cortiq-cli
hf download {REPO} {Q8} --local-dir .
cortiq upscale --model {Q8} --input photo.png --output photo_x4.png --scale 4
```

`--scale` is 1 (enhance), 2 or 4; `--creativity 0..8` sets how much the model redraws (4 by default); several `--input` pictures
run with one load. Use cortiq 0.9.25 or later. Add `--features cuda` to the install for the CUDA backend (`CMF_GPU=cuda`). Prebuilt
binaries for Linux, macOS and Windows are on the [releases page](https://github.com/infosave2007/cmf/releases).

## Examples

{examples('en')}## Files

{files('en')}
One file, nothing else to download: the transformer, FLUX.1's encoder and decoder (Apache-2.0, at the source's 16 bits) and the
configurations. The 300 projections of the 50 blocks are quantized; the embedding, the norms, the per-timestep tables and the
output layer keep the source's precision.

## Quality

{NS} test scenes of the model's repository shrunk by 4 and upscaled ×4 back (the model's own ground-truth test), the default
creativity, the same inputs for every row. "To f32": against the pictures of the authors' code in plain float32. "To the
original": against the picture before it was shrunk.

{qtable('en')}
## Performance

`cortiq upscale --scale 4`, the second pass in one process (the model loaded, weights on the device): the time from the decoded
picture to the finished one, tiles resized, encoded, transformed, decoded and blended. A tile is 1024 px of output with 25 %
overlap. Card memory is the peak `nvidia-smi` shows above the idle card. Read each backend's section on its own.

{perf('en')}## Verify

```bash
sha256sum {Q8}
cortiq verify {Q8}
```

The sums are in the repository's file list. Each stage of a tile (encoder, transformer, decoder) was compared with the reference's
tensors on the same input before any picture: `cortiq upscale --model FILE --check DUMP_DIR` repeats it
([scripts/ksr](https://github.com/infosave2007/cmf/tree/master/scripts/ksr)).

## License and credits

MIT, as the source. The model: [kandinskylab](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0); pruning and healing:
[lvladikov](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B); the autoencoder: FLUX.1-schnell by Black Forest Labs
(Apache-2.0).

## Документация на русском

[Kandinsky-ImageSR-2.0-Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B) — модель увеличения картинок от
kandinskylab, сжатая и долеченная lvladikov: увеличивает в 2 или 4 раза или улучшает картинку в её же размере (×1), один проход
трансформера на плитку, без текста, шума и сида. Здесь она упакована вместе с автокодировщиком FLUX.1 в один файл
[CMF](https://github.com/infosave2007/cmf) для `cortiq` — движка на Rust без Python и ML-фреймворков. Измерено:

- **NVIDIA L4 (24 ГБ), CUDA:** 512 → 2048 px (9 плиток) за {n(C[2048]['time'], 'ru')} с и 2048 → 8192 px (121 плитка) за {n(C[8192]['time'], 'ru')} с; код авторов на PyTorch в bfloat16 на той же карте — {n(R[2048]['time'], 'ru')} с и {n(R[8192]['time'], 'ru')} с.
- **Память:** {n(C[2048]['mem_gb'], 'ru', 1)} ГБ карты при любом размере результата против {n(R[2048]['mem_gb'], 'ru', 1)} ГБ у PyTorch; файл — {n(F['q8'] / 1e9, 'ru', 2)} ГБ вместе с автокодировщиком против 4,26 ГБ одного трансформера.
- **Ближе к float32, чем собственный режим релиза:** картинки 8-битного файла в {n(pq, 'ru', 1)} дБ PSNR от эталона float32, эталона bfloat16 — в {n(pb, 'ru', 1)} дБ ({NS} тестовых сцен, ×4).
- **Та же карта через Vulkan:** 512 → 2048 px за {n(V['time'], 'ru')} с. **MacBook Air M4, Metal:** {n(M['time'], 'ru')} с.

### Быстрый старт

```bash
cargo install --locked cortiq-cli
hf download {REPO} {Q8} --local-dir .
cortiq upscale --model {Q8} --input photo.png --output photo_x4.png --scale 4
```

`--scale` — 1 (улучшить), 2 или 4; `--creativity 0..8` — сколько модель дорисовывает (по умолчанию 4); несколько картинок в
`--input` идут с одной загрузкой. Нужна версия cortiq 0.9.25 или новее. Для бэкенда CUDA (`CMF_GPU=cuda`) добавьте к установке
`--features cuda`. Готовые сборки для Linux, macOS и Windows — на [странице релизов](https://github.com/infosave2007/cmf/releases).

### Примеры

{examples('ru')}### Файлы

{files('ru')}
Один файл, больше ничего скачивать не нужно: трансформер, кодировщик и декодер FLUX.1 (Apache-2.0, исходные 16 бит) и
конфигурации. Квантованы 300 проекций 50 блоков; эмбеддинг, нормы, таблицы по шагам и выходной слой — в исходной точности.

### Качество

{NS} тестовых сцен из репозитория модели уменьшены в 4 раза и увеличены обратно (собственный тест модели), креативность по
умолчанию, входы одинаковы для всех строк. «К f32» — против картинок кода авторов в чистом float32; «к оригиналу» — против картинки
до уменьшения.

{qtable('ru')}
### Скорость

`cortiq upscale --scale 4`, второй проход в одном процессе (модель загружена, веса на устройстве): время от раскодированной картинки
до готовой — масштабирование, кодировщик, трансформер, декодер, склейка. Плитка — 1024 px результата с перекрытием 25 %. Память карты
— пик `nvidia-smi` сверх простоя. Каждый раздел читается отдельно.

{perf('ru')}### Проверка

```bash
sha256sum {Q8}
cortiq verify {Q8}
```

Лицензия MIT, как у источника; автокодировщик FLUX.1-schnell — Apache-2.0.

## 中文文档

[Kandinsky-ImageSR-2.0-Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B) 是 kandinskylab 的单步图像超分模型，由
lvladikov 剪枝并修复：放大 2 倍或 4 倍，或在原尺寸增强（×1），每个图块只需一次 Transformer 前向，无需提示词、噪声与随机种子。这里将它与
FLUX.1 的自编码器一起打包成单个 [CMF](https://github.com/infosave2007/cmf) 文件，供 `cortiq`（纯 Rust 推理引擎，无 Python、无机器学习框架）运行。实测：

- **NVIDIA L4（24 GB），CUDA：** 512 → 2048 px（9 个图块）{n(C[2048]['time'])} 秒，2048 → 8192 px（121 个图块）{n(C[8192]['time'])} 秒；作者的 PyTorch 代码（bfloat16）在同一张卡上分别为 {n(R[2048]['time'])} 秒和 {n(R[8192]['time'])} 秒。
- **显存：** 任意输出尺寸均为 {n(C[2048]['mem_gb'], d=1)} GB，PyTorch 为 {n(R[2048]['mem_gb'], d=1)} GB；文件含自编码器共 {n(F['q8'] / 1e9, d=2)} GB，而仅 Transformer 原始权重即 4.26 GB。
- **比发布模式更接近 float32：** 8 位文件的图片与 float32 参考相差 {n(pq, d=1)} dB PSNR，bfloat16 参考为 {n(pb, d=1)} dB（{NS} 个测试场景，×4）。
- **同一张卡使用 Vulkan：** 512 → 2048 px 用时 {n(V['time'])} 秒。**MacBook Air M4，Metal：** {n(M['time'])} 秒。

### 快速开始

```bash
cargo install --locked cortiq-cli
hf download {REPO} {Q8} --local-dir .
cortiq upscale --model {Q8} --input photo.png --output photo_x4.png --scale 4
```

`--scale` 为 1（增强）、2 或 4；`--creativity 0..8` 控制重绘程度（默认 4）；`--input` 可传多张图片，只加载一次。CUDA 后端（`CMF_GPU=cuda`）安装时加
`--features cuda`。请使用 cortiq 0.9.25 或更新版本；Linux、macOS 与 Windows 的预编译程序见[发布页](https://github.com/infosave2007/cmf/releases)。

### 示例

{examples('zh')}### 文件

{files('zh')}
单个文件，无需其他下载：Transformer、FLUX.1 的编码器与解码器（Apache-2.0，保留源文件的 16 位精度）及配置。50 个块的 300 个投影被量化；嵌入、归一化、
按时间步的表与输出层保持源精度。

### 质量

模型仓库的 {NS} 个测试场景缩小 4 倍后再放大 4 倍（模型自己的对照测试），默认创造力，各行输入相同。“对 f32”：与作者代码纯 float32 的图片比较；“对原图”：与缩小前的图片比较。

{qtable('zh')}
### 性能

`cortiq upscale --scale 4`，同一进程内的第二遍（模型已加载，权重已在设备上）：从解码后的图片到成品的时间，含图块缩放、编码、Transformer、解码与拼接。每个图块为
1024 px 输出，重叠 25 %。显存为 `nvidia-smi` 高于空闲状态的峰值。各后端请分别阅读。

{perf('zh')}### 校验

```bash
sha256sum {Q8}
cortiq verify {Q8}
```

许可证 MIT，与来源一致；FLUX.1-schnell 自编码器为 Apache-2.0。""")
