---
license: other
license_name: fish-audio-community-license
license_link: LICENSE
library_name: cortiq
base_model: fishaudio/drama-3
base_model_relation: quantized
pipeline_tag: text-to-speech
tags: [cmf, cortiq, text-to-speech, voice-cloning, dialogue, expressive, moe, q4tp, q8_2f, cuda, vulkan]
language: [en, ru, zh, de, es, ja, ko, fr, pt, it, multilingual]
---

# Drama 3 — CMF

![Downloads of this model](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Finfosave%2FDrama-3-cmf%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=ff9d00&logo=huggingface) [![Downloads of all our models](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Finfosave2007%2Fcmf%2Fbadges%2Fmodel-downloads.json&label=downloads%2C%20all%20our%20models)](https://huggingface.co/infosave) [![cortiq-core downloads](https://img.shields.io/crates/d/cortiq-core?label=cortiq-core%20downloads&color=2ea44f&logo=rust)](https://crates.io/crates/cortiq-core)

**Built with Fish Audio.** [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) reads scenes aloud: up to 16
speakers in one text, cues such as `[whisper]` or `[laughs]` where they should happen, voices cloned from a recording.
Here the whole model (a 35B mixture-of-experts language model with 3B active, the codebook decoder and the 44.1 kHz audio
codec) is one [CMF](https://github.com/infosave2007/cmf) file for `cortiq`, a Rust inference engine with no Python.

- **Speech is made 4.8× faster than it plays** on an NVIDIA A100 with CUDA: 102.9 frames a second, where the authors'
  PyTorch code gives 39.7 on the same card. A second of speech is 21.5 frames.
- **20.9 GB instead of 42 GB**, and 22.7 GB of card memory at work.
- **Whisper large-v3 reads the output without an error**: 11 lines in English, Russian, Chinese, German and Spanish, two of
  them in cloned voices.
- CUDA, and Vulkan for cards of any vendor.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Quick start

```bash
cargo install cortiq-cli --features cuda          # Vulkan: cargo install cortiq-cli
hf download infosave/Drama-3-cmf --include "drama-3-q4tp*" --local-dir .
CMF_GPU=cuda cortiq tts drama-3-q4tp.cmf \
  "[excited] Look, the first train has arrived! [whisper] But do not wake the children." --out hello.wav
```

You need cortiq 0.9.77 or later: 0.9.76 does not know this model yet. `CMF_GPU=cuda` needs the NVIDIA driver and the CUDA 12 or 13 libraries; without it the
same command runs on Vulkan. The language is read from the text.

Listen, all made with `drama-3-q4tp.cmf`: [English](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/en.wav) · [Russian](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/ru.wav) · [Chinese](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/zh.wav) ·
[German](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/de.wav) · [Spanish](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/es.wav) · [joy, then a whisper](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/cues.wav) · [two speakers](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/two.wav) ·
[a scene of a minute](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/scene.wav) · [a cloned voice](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/clone.wav) ([its recording](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/voice.wav), itself made by the original model)

## Speakers, cues, voices

```bash
# two speakers and a cue
CMF_GPU=cuda cortiq tts drama-3-q4tp.cmf \
  "<|speaker:0|> Did you lock the door? <|speaker:1|> [laughs] I thought you did." --out scene.wav
# a voice from a recording: 10–30 s of one person and what they say in it
CMF_GPU=cuda cortiq tts drama-3-q4tp.cmf "This sentence is spoken in that voice." \
  --ref-audio voice.wav --ref-text "What the person says in the recording." --out clone.wav
```

| option | what it does |
|---|---|
| `<\|speaker:0\|>` … `<\|speaker:15\|>` | who speaks from here on |
| `[whisper]`, `[excited]`, `[laughs]`, `[sighs]` … | a cue in your own words, at the place where it should happen |
| `--ref-audio`, `--ref-text` | a recording of the voice (WAV) and its transcript |
| `--seed` | another take, also when one breaks off or falls silent; the same seed on the same card gives the same recording |
| `--temperature` | 1.0 by default |

A long text is cut at sentences into pieces of up to 28 s; each piece hears the first and the latest one, so the voices stay.

## In the browser

```bash
cortiq serve drama-3-q4tp.cmf
```

The page at `http://localhost:8080` has a field for the text, one for a recording of the voice, and the results to play and
download. Beside a chat model (the file in the same folder, or `--media drama-3-q4tp.cmf`) the chat gets a *Speech* mode and
*Listen* under every answer. The same over HTTP: [docs](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.md).

## Files

| file | bytes | what it is |
|---|---:|---|
| `drama-3-q4tp.cmf` | 20 889 689 886 | the default: 4-bit weights of the language model, 8-bit codebook decoder, 16-bit codec |
| `drama-3-q8_2f.cmf` | 36 511 342 366 | 8-bit language model and codebook decoder, 16-bit codec: the closest to the original |

Take `drama-3-q4tp.cmf`: it kept its full speed on a card limited to 23 GB, so 24 GB are enough. `drama-3-q8_2f.cmf` needs 38 GB.

## Speed on CUDA

One NVIDIA A100 (80 GB). The text is a scene of a minute for two speakers, cut into four pieces.

| file | frames/s | generation, × real time | speech, whole command | card memory |
|---|---:|---:|---:|---:|
| `drama-3-q4tp.cmf` | 102.9 | 4.8× | 56.3 s in 32.0 s | 22.7 GB |
| `drama-3-q8_2f.cmf` | 88.7 | 4.1× | 62.7 s in 47.6 s | 38.0 GB |

## Speed on Vulkan

The same card, text and files.

| file | frames/s | generation, × real time | speech, whole command | card memory |
|---|---:|---:|---:|---:|
| `drama-3-q4tp.cmf` | 58.4 | 2.7× | 54.0 s in 54.7 s | 21.2 GB |
| `drama-3-q8_2f.cmf` | 56.8 | 2.6× | 65.6 s in 67.5 s | 36.7 GB |

*Speech, whole command* is from the start of the program to the finished WAV, with the weights moved to the card.

## Accuracy

Against the authors' code in bf16, on its own recordings of the 11 lines, each row predicted from the rows before it:

| file | loss against the original: main code | the other nine codes | the same likeliest code | Whisper's error, 11 lines |
|---|---:|---:|---:|---:|
| `drama-3-q4tp.cmf` | +1.6 % | +1.0 % | 82.7 % | 0 % |
| `drama-3-q8_2f.cmf` | 0.0 % | +0.1 % | 92.8 % | 0 % |

A clone's likeness to its recording (cosine of WavLM speaker embeddings, two voices): 0.95 and 0.98 with `q4tp`, 0.97 and 0.98 with `q8_2f`, 0.98 and 0.98 with the original. Digits and
traditional characters in Whisper's text count as the same words.

## Verify the download

```bash
sha256sum -c drama-3-q4tp.cmf.sha256     # macOS: shasum -a 256 -c
```

## License

The weights are Fish Audio's, under the [Fish Audio Community License](LICENSE); what was changed is in [Notice](Notice).
Research and non-commercial use are free. Commercial use is free below USD 500,000 of yearly revenue; above it, and for
offering speech as a hosted service, you need an agreement with Fish Audio. **Clone a voice only with that person's
consent.** This page is neither made nor endorsed by Fish Audio. The CMF format and cortiq are Apache-2.0.

## Документация на русском

**Built with Fish Audio.** [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) озвучивает сцены: до 16 голосов в
одном тексте, ремарки вроде `[whisper]` или `[laughs]` в нужном месте, голос по записи. Здесь вся модель (языковая модель
35B со смесью экспертов, 3B активных, декодер кодов и аудиокодек 44,1 кГц) в одном файле
[CMF](https://github.com/infosave2007/cmf) для `cortiq`, движка на Rust без Python.

- **Речь создаётся в 4,8 раза быстрее, чем звучит**, на NVIDIA A100 с CUDA: 102,9 кадров в секунду; код авторов на PyTorch даёт на той же
  карте 39,7. Секунда речи — это 21,5 кадра.
- **20,9 ГБ вместо 42 ГБ**, в работе 22,7 ГБ памяти карты.
- **Whisper large-v3 распознаёт речь без ошибок**: 11 строк на английском, русском, китайском, немецком и испанском, две из
  них клонированными голосами.
- CUDA, а для карт любого производителя Vulkan.

### Быстрый старт

```bash
cargo install cortiq-cli --features cuda          # Vulkan: cargo install cortiq-cli
hf download infosave/Drama-3-cmf --include "drama-3-q4tp*" --local-dir .
CMF_GPU=cuda cortiq tts drama-3-q4tp.cmf \
  "[excited] Смотри, пришёл первый поезд! [whisper] Только не разбуди детей." --out hello.wav
```

Нужен cortiq 0.9.77 или новее: 0.9.76 эту модель ещё не знает. Для `CMF_GPU=cuda` нужны драйвер NVIDIA и библиотеки CUDA 12 или 13; без этой переменной та же
команда работает на Vulkan. Язык модель определяет по тексту.

Послушать, всё сделано файлом `drama-3-q4tp.cmf`: [русский](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/ru.wav) · [английский](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/en.wav) ·
[китайский](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/zh.wav) · [немецкий](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/de.wav) · [испанский](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/es.wav) · [радость, затем шёпот](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/cues.wav) ·
[два голоса](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/two.wav) · [сцена на минуту](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/scene.wav) · [голос по записи](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/clone.wav) ([сама запись](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/voice.wav), сделана исходной моделью)

### Голоса и ремарки

```bash
# два голоса и ремарка
CMF_GPU=cuda cortiq tts drama-3-q4tp.cmf \
  "<|speaker:0|> Ты закрыл дверь? <|speaker:1|> [laughs] Я думал, это сделал ты." --out scene.wav
# голос по записи: 10–30 с речи одного человека и её текст
CMF_GPU=cuda cortiq tts drama-3-q4tp.cmf "Это предложение сказано тем же голосом." \
  --ref-audio voice.wav --ref-text "Что человек говорит на записи." --out clone.wav
```

| параметр | что делает |
|---|---|
| `<\|speaker:0\|>` … `<\|speaker:15\|>` | кто говорит дальше |
| `[whisper]`, `[excited]`, `[laughs]`, `[sighs]` … | ремарка своими словами, там, где это должно случиться |
| `--ref-audio`, `--ref-text` | запись голоса (WAV) и её текст |
| `--seed` | другой дубль, в том числе если речь оборвалась или замолчала; то же зерно на той же карте даёт ту же запись |
| `--temperature` | по умолчанию 1.0 |

Длинный текст делится по предложениям на части до 28 с; каждая часть слышит первую и предыдущую, поэтому голоса сохраняются.

### В браузере

```bash
cortiq serve drama-3-q4tp.cmf
```

На странице `http://localhost:8080` есть поле для текста и поле для записи голоса, результат можно послушать и скачать. Рядом
с чат-моделью (файл в той же папке или `--media drama-3-q4tp.cmf`) в чате появляются режим *Озвучка* и кнопка *Прослушать* под
каждым ответом. То же по HTTP: [документация](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.ru.md).

### Файлы

| файл | байт | что это |
|---|---:|---|
| `drama-3-q4tp.cmf` | 20 889 689 886 | основной: языковая модель в 4 битах, декодер кодов в 8, кодек в 16 |
| `drama-3-q8_2f.cmf` | 36 511 342 366 | языковая модель и декодер кодов в 8 битах, кодек в 16: ближе всего к оригиналу |

Берите `drama-3-q4tp.cmf`: при ограничении памяти карты до 23 ГБ он сохранил полную скорость, то есть 24 ГБ хватает. Для `drama-3-q8_2f.cmf` нужно 38 ГБ.

### Скорость на CUDA

Одна NVIDIA A100 (80 ГБ). Текст — сцена на минуту для двух голосов, четыре части.

| файл | кадров/с | генерация, × реального времени | речь, вся команда | память карты |
|---|---:|---:|---:|---:|
| `drama-3-q4tp.cmf` | 102,9 | 4,8× | 56,3 с за 32,0 с | 22,7 ГБ |
| `drama-3-q8_2f.cmf` | 88,7 | 4,1× | 62,7 с за 47,6 с | 38,0 ГБ |

### Скорость на Vulkan

Та же карта, текст и файлы.

| файл | кадров/с | генерация, × реального времени | речь, вся команда | память карты |
|---|---:|---:|---:|---:|
| `drama-3-q4tp.cmf` | 58,4 | 2,7× | 54,0 с за 54,7 с | 21,2 ГБ |
| `drama-3-q8_2f.cmf` | 56,8 | 2,6× | 65,6 с за 67,5 с | 36,7 ГБ |

*Вся команда* — от запуска программы до готового WAV, вместе с переносом весов на карту.

### Точность

Сравнение с кодом авторов в bf16 на его собственных записях 11 строк; каждая строка предсказана по предыдущим:

| файл | потеря к оригиналу: главный код | остальные девять кодов | тот же самый вероятный код | ошибка Whisper, 11 строк |
|---|---:|---:|---:|---:|
| `drama-3-q4tp.cmf` | +1,6 % | +1,0 % | 82,7 % | 0 % |
| `drama-3-q8_2f.cmf` | 0,0 % | +0,1 % | 92,8 % | 0 % |

Сходство клона с записью (косинус эмбеддингов голоса WavLM, два голоса): 0,95 и 0,98 у `q4tp`, 0,97 и 0,98 у `q8_2f`, 0,98 и 0,98 у оригинала. Цифры и
традиционные иероглифы в тексте Whisper считаются теми же словами.

### Проверка файла

```bash
sha256sum -c drama-3-q4tp.cmf.sha256     # macOS: shasum -a 256 -c
```

### Лицензия

Веса принадлежат Fish Audio, лицензия [Fish Audio Community License](LICENSE); что изменено, написано в [Notice](Notice).
Исследования и некоммерческое использование бесплатны. Коммерческое бесплатно при выручке до 500 000 долларов в год; выше
этой суммы и для сервиса озвучки по сети нужен договор с Fish Audio. **Клонируйте голос только с согласия человека.** Страница
сделана не Fish Audio и не одобрена ими. Формат CMF и cortiq — Apache-2.0.

## 中文说明

**Built with Fish Audio.** [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) 能朗读整场戏：一段文字里最多 16 位说话人，
在需要的位置写入 `[whisper]`、`[laughs]` 等提示，并可用录音克隆声音。这里把整个模型（35B 混合专家语言模型，每次激活 3B；码本解码器；
44.1 kHz 音频编解码器）放进一个 [CMF](https://github.com/infosave2007/cmf) 文件，供不依赖 Python 的 Rust 推理引擎 `cortiq` 使用。

- **生成速度是播放速度的 4.8 倍**：NVIDIA A100 + CUDA 每秒 102.9 帧；作者的 PyTorch 代码在同一张卡上为 39.7 帧。一秒语音为 21.5 帧。
- **20.9 GB，原模型 42 GB**；运行时占用显存 22.7 GB。
- **Whisper large-v3 识别无误**：英语、俄语、中文、德语、西班牙语共 11 句，其中两句为克隆的声音。
- 支持 CUDA，也支持适用于各品牌显卡的 Vulkan。

### 快速开始

```bash
cargo install cortiq-cli --features cuda          # Vulkan: cargo install cortiq-cli
hf download infosave/Drama-3-cmf --include "drama-3-q4tp*" --local-dir .
CMF_GPU=cuda cortiq tts drama-3-q4tp.cmf \
  "[excited] 快看，第一班火车到了！[whisper] 不过别吵醒孩子们。" --out hello.wav
```

需要 cortiq 0.9.77 或更高版本：0.9.76 还不支持此模型。`CMF_GPU=cuda` 需要 NVIDIA 驱动和 CUDA 12 或 13 的库；不设置它，同样的命令在 Vulkan 上运行。语言由文字自动判断。

试听（均由 `drama-3-q4tp.cmf` 生成）：[中文](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/zh.wav) · [英语](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/en.wav) · [俄语](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/ru.wav) · [德语](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/de.wav) ·
[西班牙语](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/es.wav) · [先兴奋后耳语](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/cues.wav) · [两位说话人](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/two.wav) · [一分钟的场景](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/scene.wav) · [克隆的声音](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/clone.wav)（[原录音](https://huggingface.co/infosave/Drama-3-cmf/resolve/main/samples/voice.wav)，由原模型生成）

### 说话人、提示与声音

```bash
# 两位说话人和一个提示
CMF_GPU=cuda cortiq tts drama-3-q4tp.cmf \
  "<|speaker:0|> 你锁门了吗？ <|speaker:1|> [laughs] 我以为是你锁的。" --out scene.wav
# 用录音克隆声音：一个人 10–30 秒的录音及其文字
CMF_GPU=cuda cortiq tts drama-3-q4tp.cmf "这句话用同一个声音说出。" \
  --ref-audio voice.wav --ref-text "录音里说的话。" --out clone.wav
```

| 选项 | 作用 |
|---|---|
| `<\|speaker:0\|>` … `<\|speaker:15\|>` | 从这里开始由谁说话 |
| `[whisper]`、`[excited]`、`[laughs]`、`[sighs]` … | 用自己的话写提示，放在应当发生的位置 |
| `--ref-audio`、`--ref-text` | 声音的录音（WAV）及其文字 |
| `--seed` | 换一次演绎，语音中断或变成静音时也可使用；同一张卡上相同的种子得到相同的录音 |
| `--temperature` | 默认 1.0 |

长文字按句子切成最长 28 秒的段落；每段都会参考第一段和上一段，因此声音保持一致。

### 在浏览器中使用

```bash
cortiq serve drama-3-q4tp.cmf
```

打开 `http://localhost:8080`：可输入文字、上传声音录音、播放并下载结果。与聊天模型一起使用时（文件放在同一文件夹，或加
`--media drama-3-q4tp.cmf`），聊天中会出现*语音*模式，每条回答下方会有*朗读*按钮。HTTP 接口见
[文档](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.zh.md)。

### 文件

| 文件 | 字节 | 说明 |
|---|---:|---|
| `drama-3-q4tp.cmf` | 20 889 689 886 | 默认：语言模型 4 位，码本解码器 8 位，编解码器 16 位 |
| `drama-3-q8_2f.cmf` | 36 511 342 366 | 语言模型和码本解码器 8 位，编解码器 16 位：最接近原模型 |

请选择 `drama-3-q4tp.cmf`：把显存限制为 23 GB 时速度不变，因此 24 GB 显卡足够。`drama-3-q8_2f.cmf` 需要 38 GB。

### CUDA 速度

一张 NVIDIA A100（80 GB）。文字为两位说话人的一分钟场景，分成四段。

| 文件 | 帧/秒 | 生成，× 实时 | 语音，整条命令 | 显存 |
|---|---:|---:|---:|---:|
| `drama-3-q4tp.cmf` | 102.9 | 4.8× | 56.3 秒，用时 32.0 秒 | 22.7 GB |
| `drama-3-q8_2f.cmf` | 88.7 | 4.1× | 62.7 秒，用时 47.6 秒 | 38.0 GB |

### Vulkan 速度

同一张卡、同样的文字和文件。

| 文件 | 帧/秒 | 生成，× 实时 | 语音，整条命令 | 显存 |
|---|---:|---:|---:|---:|
| `drama-3-q4tp.cmf` | 58.4 | 2.7× | 54.0 秒，用时 54.7 秒 | 21.2 GB |
| `drama-3-q8_2f.cmf` | 56.8 | 2.6× | 65.6 秒，用时 67.5 秒 | 36.7 GB |

*整条命令*：从程序启动到 WAV 完成，包括把权重移到显卡的时间。

### 精度

与作者的 bf16 代码比较，使用其自己生成的 11 句录音，每一行都由前面的行预测：

| 文件 | 相对原模型的损失：主码 | 其余九码 | 最可能的码相同 | Whisper 错误率，11 句 |
|---|---:|---:|---:|---:|
| `drama-3-q4tp.cmf` | +1.6 % | +1.0 % | 82.7 % | 0 % |
| `drama-3-q8_2f.cmf` | 0.0 % | +0.1 % | 92.8 % | 0 % |

克隆声音与录音的相似度（WavLM 说话人嵌入的余弦，两个声音）：`q4tp` 0.95 和 0.98，`q8_2f` 0.97 和 0.98，原模型 0.98 和 0.98。Whisper 文本中的数字和繁体字按相同的词计算。

### 校验文件

```bash
sha256sum -c drama-3-q4tp.cmf.sha256     # macOS: shasum -a 256 -c
```

### 许可

权重属于 Fish Audio，采用 [Fish Audio Community License](LICENSE)；改动说明见 [Notice](Notice)。研究和非商业用途免费。年收入低于 50 万美元的
商业用途免费；超过此数额，或以网络服务形式提供语音合成，需要与 Fish Audio 签订协议。**只有在本人同意的情况下才能克隆其声音。**
本页面并非由 Fish Audio 制作，也未获其认可。CMF 格式和 cortiq 采用 Apache-2.0。
