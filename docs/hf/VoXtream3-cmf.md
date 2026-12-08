---
license: cc-by-nc-4.0
library_name: cortiq
base_model: herimor/voxtream3
base_model_relation: quantized
pipeline_tag: text-to-speech
tags:
  - cmf
  - cortiq
  - text-to-speech
  - voice-cloning
  - zero-shot
  - multilingual
  - cpu
language:
  - multilingual
  - af
  - am
  - as
  - az
  - ba
  - be
  - bg
  - bn
  - bs
  - ca
  - cs
  - cy
  - da
  - de
  - el
  - en
  - es
  - et
  - eu
  - fa
  - fi
  - fr
  - ga
  - gn
  - gu
  - hi
  - hr
  - hu
  - hy
  - id
  - is
  - it
  - ka
  - kk
  - kn
  - ko
  - ku
  - ky
  - lt
  - lv
  - mi
  - mk
  - ml
  - mr
  - ms
  - nb
  - ne
  - nl
  - om
  - or
  - pa
  - pl
  - pt
  - ro
  - ru
  - sd
  - sk
  - sl
  - sq
  - sr
  - sv
  - sw
  - ta
  - te
  - ti
  - tr
  - tt
  - ug
  - uk
  - ur
  - uz
  - vi
---

# VoXtream3 — CMF

[VoXtream3](https://huggingface.co/herimor/voxtream3) by Nikita Torgashov, Gustav Eje Henter and Gabriel Skantze
speaks in the voice of a short recording made in any language. This is the model, its Mimi codec and its ReDimNet2
speaker encoder in one [CMF](https://github.com/infosave2007/cmf) file for `cortiq`, a Rust inference engine with
no Python. It runs on an ordinary CPU; no GPU is needed.

- **Faster than real time on 4 CPU cores:** 1.68× with a saved voice and 1.01× from a recording, measured on an
  AMD EPYC (Zen 2, AVX2). On the same machine the release's llama.cpp path runs at 0.53× and its PyTorch path at 0.14×.
- **Closer to the float32 model than the release on a GPU:** 4.1 % of the acoustic codes differ from float32's in
  English and 7.7 % in Russian. For the release's PyTorch bf16 on CUDA the figures are 7.6 % and 10.4 %.
- **Whisper large-v3-turbo transcribes the output word for word** in 9 of the 10 languages checked: English,
  Russian, German, Spanish, French, Italian, Portuguese, Polish and Turkish. In Ukrainian, 2 runs of 9 swallowed the
  opening word.
- **Small:** one 668 MB file; a voice is saved in under 40 KB and reused without the recording.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Quick start

```bash
cargo install cortiq-cli          # or a binary from https://github.com/infosave2007/cmf/releases
sudo apt install espeak-ng        # macOS: brew install espeak-ng · Windows: the eSpeak NG installer
hf download infosave/VoXtream3-cmf voxtream3-q8_2f.cmf voices/en_male.json --local-dir .
cortiq tts voxtream3-q8_2f.cmf "Hello! This voice runs on an ordinary CPU." --lang en \
  --voice-file voices/en_male.json --out hello.wav
```

You need cortiq 0.9.38 or later.

Samples, made on a CPU with the commands on this page:
- [English](https://huggingface.co/infosave/VoXtream3-cmf/resolve/main/samples/en.wav) and [Russian](https://huggingface.co/infosave/VoXtream3-cmf/resolve/main/samples/ru.wav), each in a voice of its own language;
- the English voices speaking [German](https://huggingface.co/infosave/VoXtream3-cmf/resolve/main/samples/de.wav), [Spanish](https://huggingface.co/infosave/VoXtream3-cmf/resolve/main/samples/es.wav), [French](https://huggingface.co/infosave/VoXtream3-cmf/resolve/main/samples/fr.wav), [Italian](https://huggingface.co/infosave/VoXtream3-cmf/resolve/main/samples/it.wav),
  [Portuguese](https://huggingface.co/infosave/VoXtream3-cmf/resolve/main/samples/pt.wav) and [Turkish](https://huggingface.co/infosave/VoXtream3-cmf/resolve/main/samples/tr.wav);
- the Russian voices speaking [Polish](https://huggingface.co/infosave/VoXtream3-cmf/resolve/main/samples/pl.wav) and [Ukrainian](https://huggingface.co/infosave/VoXtream3-cmf/resolve/main/samples/uk.wav).

## Clone a voice

```bash
# 3–20 s of one speaker (WAV, any sample rate); --voice-file saves the encoded voice
cortiq tts voxtream3-q8_2f.cmf "Привет! Это мой голос." --lang ru \
  --ref-audio me.wav --voice-file me.json --out first.wav
# afterwards: the saved voice, in any language, without the recording
cortiq tts voxtream3-q8_2f.cmf "This is still my voice." --lang en --voice-file me.json --out second.wav
```

| option | what it does |
|---|---|
| `--lang` | the language of the text: `en`, `ru`, `de`, `fr`, `es`, `uk`, `kk`, …; English by default |
| `--ref-audio` | the voice to clone: one speaker, 3–20 s, any language, WAV; longer audio is cut at 20 s |
| `--voice-file` | with `--ref-audio`, saves the encoded voice; on its own, uses a saved voice |
| `--speed` | the pace in syllables a second, 2–6; without it, the voice's own pace |
| `--seed` | the sampling seed |
| `CMF_THREADS=4` | how many CPU threads to use (by default, all logical cores but one) |

`voices/` holds `en_male`, `en_female`, `ru_male` and `ru_female`, encoded from
[herimor/voxtream3-prompts](https://huggingface.co/datasets/herimor/voxtream3-prompts) (CC-BY-4.0). A voice
recorded in one language can speak any other.

## Languages

These 72 languages go through espeak-ng: af am as az ba be bg bn bs ca cs cy da de el en es et eu fa fi fr ga gn gu
hi hr hu hy id is it ka kk kn ko ku ky lt lv mi mk ml mr ms nb ne nl om or pa pl pt ro ru sd sk sl sq sr sv sw ta
te ti tr tt ug uk ur uz vi.

- English uses the release's front end exactly (numbers, times, currency, abbreviations).
- The other languages use the release's multilingual normalizer.
- Russian takes espeak-ng's stress, which is also the release's fallback; the release's RUAccent model is not ported.
- Not ported yet: Arabic, Mandarin, Cantonese, Hebrew, Japanese, Mongolian, Maltese and Thai. The release reads
  these with front ends of their own.

The release phonemized its data with espeak-ng 1.52. A system package may be older (Ubuntu 24.04 ships 1.51). To
use 1.52, point `CMF_ESPEAK_LIB` at its library and `CMF_ESPEAK_DATA` at its `espeak-ng-data`; the
`espeakng-loader` wheel on PyPI carries both.

## Speed

### CPU · Google Colab, AMD EPYC 7B12 (Zen 2)

**Stand:**
- Colab's CPU runtime: 4 cores / 8 threads, AVX2, no GPU.
- One sentence: 4.3 s of speech in English, 4.7 s in Russian. The model is already loaded; two rounds.
- × real time = seconds of speech ÷ seconds from the text (and the recording) to the last sample.

![Speed on a 4-core CPU](assets/speed_en.png)

| threads | saved voice | from the recording | release, llama.cpp GGUF q8_0 | release, PyTorch f32 |
|---|---:|---:|---:|---:|
| 8 | 1.80–1.90× | 1.06–1.18× | — | — |
| 4 | 1.64–1.71× | 0.92–1.06× | 0.53× | 0.14× |
| 1 | 0.63–0.66× | 0.40–0.42× | 0.29–0.39× | — |

The release ran its own `voxtream` 0.3.0 commands on the same text, with the same prompt.

### CPU · Intel Core i9-11900K (8 cores, AVX-512)

**Stand:** the same English sentence with a saved voice; × real time.

| threads | 16 | 4 | 1 |
|---|---:|---:|---:|
| cortiq | 3.1–3.7× | 3.25× | 1.05× |

### CPU · MacBook Air M4 (24 GB)

**Stand:** the macOS release binary, 4 threads, a saved voice, an English and a Russian sentence: 2.1–3.3× real time.

## Accuracy

![Accuracy against the float32 model](assets/accuracy_en.png)

**How it was measured:**
- Teacher forcing along a PyTorch float32 run: every step starts from the reference's state, so each number is a
  one-step prediction.
- cortiq ran on the CPU with this file. The release ran its own PyTorch bf16 path on CUDA (RTX 3060).

**Results:**
- The relative error of the latent is 4.2 % (English) and 4.8 % (Russian) for cortiq, against 7.3 % and 6.7 % for
  the release on CUDA.
- With 8-bit activations, the codes differed on 12.3 % and 13.7 % of the steps. That is the "CPU sounds worse than
  GPU" effect, so cortiq keeps the activations in f32.

Whisper large-v3-turbo transcribed one sentence in each language ("Hello! This voice runs on an ordinary CPU,
without a graphics card." and its translations), with seed 1 and 4 threads:

| language | voice | CER |
|---|---|---:|
| English | en_male, en_female | 0 % |
| Russian | ru_female, ru_male | 0 % |
| German, Italian, Turkish | en_male | 0 % |
| Spanish, French, Portuguese | en_female | 0 % |
| Polish | ru_male | 0 % |
| Ukrainian | ru_female | 11.3 % |

In the Ukrainian run the opening «Привіт!» came out too short to be heard. Across 3 voices × 3 seeds, 7 of the 9
runs were read word for word.

## Files

| file | size | what it is |
|---|---:|---|
| `voxtream3-q8_2f.cmf` | 668 MB | the model's matrices in 8 bits with two scale fields (q8_2f), the Mimi codec and the ReDimNet2-B3 speaker encoder |
| `voices/*.json` | 20–36 KB | saved voices for `--voice-file` |

```bash
sha256sum voxtream3-q8_2f.cmf
# 3f01a8a60110a23d9b52801b8af4aaa6f04ce87671e5b5441554e1c49cd9960d  (667 824 896 bytes)
```

To pack it yourself (`cortiq voxtream-pack`):
- `config.json`, `model.safetensors` and `phoneme_vocab.json` come from [herimor/voxtream3](https://huggingface.co/herimor/voxtream3);
- `generator.json` and `speaking_rate.json` come from `configs/` of [herimor/voxtream](https://github.com/herimor/voxtream);
- `tokenizer-e351c8d8-checkpoint125.safetensors` comes from [kyutai/moshiko-pytorch-bf16](https://huggingface.co/kyutai/moshiko-pytorch-bf16);
- `b3-vb2+vox2+cnc2_v0-lm.pt` comes from [PalabraAI/redimnet2 v1.0.0](https://github.com/PalabraAI/redimnet2/releases/tag/v1.0.0).

```bash
cortiq voxtream-pack voxtream3/ --mimi tokenizer-e351c8d8-checkpoint125.safetensors \
  --speaker b3-vb2+vox2+cnc2_v0-lm.pt --output voxtream3-q8_2f.cmf
```

## License

- **VoXtream3:** the weights are released under CC-BY-NC-4.0 (non-commercial use only), because some of the training
  corpora are non-commercial; see [herimor/voxtream3](https://huggingface.co/herimor/voxtream3).
- **Mimi codec:** Kyutai, CC-BY-4.0.
- **ReDimNet2:** PalabraAI, MIT.
- **Voices in `voices/`:** from herimor/voxtream3-prompts, CC-BY-4.0.
- **CMF and cortiq:** Apache-2.0.

Do not generate anyone's speech without their consent.

```bibtex
@article{torgashov2026voxtream3,
  author  = {Torgashov, Nikita and Henter, Gustav Eje and Skantze, Gabriel},
  title   = {Vo{X}tream3: {E}fficient {S}treaming {M}ultilingual {TTS}},
  journal = {arXiv:2612.07804},
  year    = {2026}
}
```

## Документация на русском

[VoXtream3](https://huggingface.co/herimor/voxtream3) (Никита Торгашов, Gustav Eje Henter, Gabriel Skantze) говорит
голосом короткой записи на любом языке. Здесь модель, её кодек Mimi и энкодер голоса ReDimNet2 в одном файле
[CMF](https://github.com/infosave2007/cmf) для `cortiq` — движка на Rust без Python. Работает на обычном процессоре,
GPU не нужен.

- **Быстрее реального времени на 4 ядрах CPU:** 1,68× с сохранённым голосом и 1,01× из записи (AMD EPYC, Zen 2,
  AVX2). На той же машине путь llama.cpp из релиза даёт 0,53×, путь PyTorch — 0,14×.
- **Ближе к float32-модели, чем релиз на GPU:** от кодов float32 отличаются 4,1 % акустических кодов на английском и
  7,7 % на русском. У PyTorch bf16 из релиза на CUDA — 7,6 % и 10,4 %.
- **Whisper large-v3-turbo распознаёт речь слово в слово** в 9 из 10 проверенных языков: английский, русский,
  немецкий, испанский, французский, итальянский, португальский, польский и турецкий. В украинском 2 запуска из 9
  проглотили первое слово.
- **Компактно:** один файл 668 МБ; голос сохраняется в файл до 40 КБ и используется без записи.

### Быстрый старт

```bash
cargo install cortiq-cli          # или бинарник с https://github.com/infosave2007/cmf/releases
sudo apt install espeak-ng        # macOS: brew install espeak-ng · Windows: установщик eSpeak NG
hf download infosave/VoXtream3-cmf voxtream3-q8_2f.cmf voices/ru_female.json --local-dir .
cortiq tts voxtream3-q8_2f.cmf "Привет! Этот голос работает на обычном процессоре." --lang ru \
  --voice-file voices/ru_female.json --out privet.wav
```

Нужен cortiq 0.9.38 или новее.

### Клонирование голоса

```bash
# 3–20 с речи одного человека (WAV, любая частота); --voice-file сохраняет голос
cortiq tts voxtream3-q8_2f.cmf "Привет! Это мой голос." --lang ru \
  --ref-audio me.wav --voice-file me.json --out first.wav
# дальше — сохранённый голос, на любом языке, без записи
cortiq tts voxtream3-q8_2f.cmf "This is still my voice." --lang en --voice-file me.json --out second.wav
```

Параметры:
- `--lang` — язык текста;
- `--ref-audio` — запись голоса;
- `--voice-file` — с `--ref-audio` сохраняет голос, без неё использует сохранённый;
- `--speed` — темп, слогов в секунду (2–6);
- `--seed` — зерно сэмплирования;
- `CMF_THREADS` — число потоков.

Голоса `en_male`, `en_female`, `ru_male`, `ru_female` лежат в `voices/`; они сделаны из
herimor/voxtream3-prompts (CC-BY-4.0).

### Языки

Через espeak-ng работают 72 языка (список выше, в разделе Languages).
- Английский идёт через фронтенд релиза один в один.
- Остальные языки идут через многоязычный нормализатор релиза.
- Ударение в русском берётся из espeak-ng: это запасной путь релиза, модель RUAccent не перенесена.
- Пока не перенесены: арабский, китайский (мандаринский и кантонский), иврит, японский, монгольский, мальтийский и
  тайский. Для них у релиза свои фронтенды.

Релиз обучен на espeak-ng 1.52. Если системная версия старше, задайте `CMF_ESPEAK_LIB` и `CMF_ESPEAK_DATA`, например из
колеса `espeakng-loader`.

### Скорость

Стенд — Google Colab CPU, AMD EPYC 7B12 (Zen 2), 4 ядра / 8 потоков, AVX2, без GPU. Одна фраза (4,3–4,7 с речи),
модель уже загружена.

![Скорость на 4 ядрах CPU](assets/speed_ru.png)

| потоки | сохранённый голос | из записи | релиз, llama.cpp GGUF q8_0 | релиз, PyTorch f32 |
|---|---:|---:|---:|---:|
| 8 | 1,80–1,90× | 1,06–1,18× | — | — |
| 4 | 1,64–1,71× | 0,92–1,06× | 0,53× | 0,14× |
| 1 | 0,63–0,66× | 0,40–0,42× | 0,29–0,39× | — |

Intel Core i9-11900K с сохранённым голосом: 16 потоков — 3,1–3,7×, 4 — 3,25×, 1 — 1,05×. MacBook Air M4 (бинарник
релиза для macOS, 4 потока, сохранённый голос): 2,1–3,3×.

### Точность

![Точность относительно float32](assets/accuracy_ru.png)

Измерено методом teacher forcing вдоль прогона PyTorch float32. cortiq работал на CPU с этим файлом; релиз — через
свой PyTorch bf16 на CUDA (RTX 3060).

Whisper large-v3-turbo распознавал по одной фразе на каждом языке (seed 1, 4 потока):
- английский, русский, немецкий, испанский, французский, итальянский, португальский, польский, турецкий — CER 0 %;
- украинский — 11,3 %: первое «Привіт!» вышло слишком коротким. Из 9 запусков (3 голоса × 3 seed) 7 распознаны
  слово в слово.

### Файлы и лицензия

- `voxtream3-q8_2f.cmf` (668 МБ, sha256 выше): матрицы в 8 битах (q8_2f), кодек Mimi и ReDimNet2-B3.
- Лицензии:
  - веса VoXtream3 — CC-BY-NC-4.0, только некоммерческое использование;
  - Mimi — CC-BY-4.0;
  - ReDimNet2 — MIT;
  - голоса — CC-BY-4.0;
  - CMF и cortiq — Apache-2.0.
- Не синтезируйте чужую речь без согласия человека.

## 中文说明

[VoXtream3](https://huggingface.co/herimor/voxtream3)（Nikita Torgashov、Gustav Eje Henter、Gabriel Skantze）
用任意语言的一段短录音克隆音色。本仓库把模型、Mimi 编解码器和 ReDimNet2 说话人编码器打包成一个
[CMF](https://github.com/infosave2007/cmf) 文件，供 `cortiq`（无需 Python 的 Rust 推理引擎）使用，普通 CPU 即可运行，
不需要 GPU。

- **4 核 CPU 上快于实时：** 使用已保存的音色为 1.68×，从录音开始为 1.01×（AMD EPYC Zen 2，AVX2）。
  同一台机器上，原版的 llama.cpp 路径为 0.53×，PyTorch 路径为 0.14×。
- **比 GPU 上的原版更接近 float32 模型：** 与 float32 不同的声学码，英语为 4.1%，俄语为 7.7%；
  原版 PyTorch bf16 在 CUDA 上为 7.6% 和 10.4%。
- **Whisper large-v3-turbo 逐字识别：** 在测试的 10 种语言中有 9 种逐字正确（英语、俄语、德语、西班牙语、法语、
  意大利语、葡萄牙语、波兰语、土耳其语）。乌克兰语 9 次运行中有 2 次吞掉了第一个词。

### 快速开始

```bash
cargo install cortiq-cli          # 或从 https://github.com/infosave2007/cmf/releases 下载二进制
sudo apt install espeak-ng        # macOS: brew install espeak-ng · Windows: eSpeak NG 安装包
hf download infosave/VoXtream3-cmf voxtream3-q8_2f.cmf voices/en_female.json --local-dir .
cortiq tts voxtream3-q8_2f.cmf "Hello! This voice runs on an ordinary CPU." --lang en \
  --voice-file voices/en_female.json --out hello.wav
```

需要 cortiq 0.9.38 或更新版本。

### 克隆音色

用 `--ref-audio` 指定一段录音：同一说话人，3–20 秒，WAV 格式，任意语言。同时加上 `--voice-file me.json`，
即可保存编码后的音色（不超过 40 KB）。之后单独使用 `--voice-file me.json`，无需录音，可以说任何语言。
`--speed` 设置语速，单位为每秒音节数（2–6）。

### 语言

通过 espeak-ng 支持 72 种语言，列表见上文的 Languages 部分。
- 普通话、粤语、阿拉伯语、希伯来语、日语、蒙古语、马耳他语和泰语尚未移植，原版为这些语言使用各自的前端。
- 原版的训练数据使用 espeak-ng 1.52 做音素化。

### 速度与准确度

![4 核 CPU 上的速度](assets/speed_zh.png)

![相对 float32 的准确度](assets/accuracy_zh.png)

测试平台：Google Colab CPU，AMD EPYC 7B12（Zen 2），4 核 / 8 线程，无 GPU。

| 线程 | 已保存的音色 | 从录音开始 | 原版 llama.cpp GGUF q8_0 | 原版 PyTorch f32 |
|---|---:|---:|---:|---:|
| 4 | 1.64–1.71× | 0.92–1.06× | 0.53× | 0.14× |
| 1 | 0.63–0.66× | 0.40–0.42× | 0.29–0.39× | — |

MacBook Air M4（macOS 发布版二进制，4 线程，已保存的音色）：2.1–3.3× 实时。

### 许可

- VoXtream3 权重：CC-BY-NC-4.0，仅限非商业用途。
- Mimi：CC-BY-4.0。
- ReDimNet2：MIT。
- 音色文件：CC-BY-4.0。
- CMF 与 cortiq：Apache-2.0。

未经本人同意，请勿合成他人的声音。
