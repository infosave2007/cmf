---
license: gpl-3.0
library_name: cortiq
base_model: TelegramMessenger/TinyASR
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
tags: [cmf, cortiq, asr, speech-recognition, language-identification, multilingual, int4, on-device, zipformer, zapformer, cuda, vulkan, metal]
language: [af, am, ar, as, az, ba, be, bg, bn, bs, cs, da, de, el, en, es, et, fa, fi, fr, gu, he, hi, hr, hu, hy, id, is, it, ja, ka, kk, km, kn, ko, ku, ky, lo, lt, lv, mk, ml, mn, mr, ms, my, nb, nl, nn, or, pa, pl, pt, ro, ru, si, sk, sl, sq, sr, sv, ta, te, tg, th, tk, tr, tt, uk, ur, uz, vi, yue, zh]
---

# TinyASR — CMF

![Downloads of this model](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Finfosave%2FTinyASR-cmf%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=ff9d00&logo=huggingface) [![Downloads of all our models](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Finfosave2007%2Fcmf%2Fbadges%2Fmodel-downloads.json&label=downloads%2C%20all%20our%20models)](https://huggingface.co/infosave) [![cortiq-core downloads](https://img.shields.io/crates/d/cortiq-core?label=cortiq-core%20downloads&color=2ea44f&logo=rust)](https://crates.io/crates/cortiq-core)

[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) writes down speech in 75 languages, with capitals and
punctuation. Here all its 38 language packs, the voice activity network and the detection of the language are one
[CMF](https://github.com/infosave2007/cmf) file for `cortiq`, a Rust inference engine with no Python.

- **Half an hour of speech in 2.1 s on a MacBook Air M4**, 846× faster than it plays. The authors' runtime takes
  9.0 s on the same laptop.
- **1011 MB for all 75 languages** instead of 1 360 MB in 38 gzipped packs, with the same weights to the bit. One pack is a
  file of its own of 32–39 MB.
- **You need not name the language.** Every phrase is told apart on its own, so a recording may change from one language to
  another.
- **The same accuracy**: a mean error of 16.23 % against 16.37 % of the original over 94 languages and variants.
- Metal, CUDA, Vulkan for cards of any vendor, and the processor alone.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Ten languages in one recording

<audio controls src="https://huggingface.co/infosave/TinyASR-cmf/resolve/main/examples/ten-languages.mp3"></audio>

`cortiq transcribe TinyASR-all.cmf ten-languages.mp3` with no hint of a language: two minutes written down in 0.9 s on a MacBook Air M4, the ten packs unpacked
on the way. The text is as it came out.

| found | text |
|---|---|
| English | To the north and within Easy Reach is a romantic and fascinating town of Centra, and which was made famous to foreigners after a glowing account of its splendorous recorded by Lord Byron. |
| Russian | Во всех научных вопросах, включая психологию, были приняты взгляды Аристотеля. |
| Chinese | 桥下垂直径空15米，该项目于2011年8月完工，但直到2017年3月才开始通车。 |
| German | Wenn Sie den Film «Das Vermächtnis der Tempelritte» gesehen haben, denken Sie vielleicht, dass auf der Rückseite der Unabhängigkeitserklärung eine Schatzkarte gezeichnet wurde. |
| Japanese | バルセーナの公用語はカタルウネゴとスペイン語です。約半数がカタルイネガを好み、大多数がカタルウネコを理解し、ほぼ全員がスペイン語を知っています。 |
| Hindi | ऐसी कोई वैश्विक परिभाषा नहीं है जिसके लिए निर्मित सामान एंटिक होते हैं, कुछ कर एजेंसियाँ 100 साल से पुराने सामान को एंटिक के तौर पर परिभाषित करती हैं. |
| Ukrainian | Місячна кора становить приблизно 70 кілометрів у товщину на ближній стороні та 100 кілометрів у товщину на дальній стороні. |
| Spanish | Fue tanta la cantidad de gente que se concentró que no todos pudieron acceder al funeral en la plaza de San Pedro. |
| Arabic | يتم دعم التعلم التفاعلي في البرنامج داخليا، ويهدف إلى طرح الأسئلة والتحفيز وشرح الإجراءات التي قد يكون من الصعب على الطالب التعامل معها بمفرده. |
| French | Il ajoutait qu'on ne devrait cependant pas leur demander d'assumer des obligations qui dépassent leur stade de développant, leur responsabilité et leurs capacités. |

## Quick start

```bash
cargo install cortiq-cli                         # NVIDIA: add --features cuda
hf download infosave/TinyASR-cmf TinyASR-all.cmf --local-dir .
cortiq transcribe TinyASR-all.cmf meeting.wav
```

You need cortiq 0.9.81 or later; it is about to be released, and 0.9.80 does not open these files. WAV is read directly; mp3, m4a, ogg, video and the rest go through `ffmpeg`.

```bash
cortiq transcribe TinyASR-all.cmf talk.mp3 --language ru          # the language is known
cortiq transcribe TinyASR-all.cmf talk.mp3 --language ru,en,kk    # one of these, phrase by phrase
cortiq transcribe TinyASR-all.cmf talk.mp3 --out talk.srt         # subtitles
cortiq transcribe TinyASR-all.cmf a.wav b.wav --json --timestamps # words with their times
```

`--beam 1` is the fastest; the default, 4, makes a few errors less.

## In the browser and for other programs

```bash
cortiq serve TinyASR-all.cmf --port 8080
```

The page at `http://localhost:8080` takes a recording, a video or the microphone. Programs that speak the OpenAI protocol use
the same address:

```bash
curl http://localhost:8080/v1/audio/transcriptions -F file=@talk.mp3
curl http://localhost:8080/v1/audio/transcriptions -F file=@talk.mp3 -F language=ru -F response_format=srt
```

Without `language` the server tells the language itself. More: [docs](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.md).

## How the language is found

The original comes with a small detector, a Whisper-tiny encoder of 8 million weights. Beside its own answer stands the router of cortiq:
every language has a small subspace made from its examples alone, and the language whose subspace rebuilds the phrase with
the least error wins. The router takes 55 µs for 73 languages. It needed no training to
add what the detector misses: Kyrgyz went from 0 to 50 clips right out of 60, Odia from 23 to 56, Sorani Kurdish from 30 to 50.

| language told right, % | the detector alone | the router alone | both, as in the file |
|---|---:|---:|---:|
| YouTube, 1 609 clips in 32 languages | 93.2 | 90.1 | **93.4** |
| FLEURS test, 4 066 clips in 68 languages | 88.0 | 95.6 | **94.4** |
| FLEURS test by a router that has heard YouTube only, 3 826 clips in 64 languages | 90.7 | 86.6 | **91.4** |

The router's examples are other clips from YouTube and the FLEURS dev set, which was recorded as FLEURS test was; the last row shows what the router gives on
a kind of sound it has no examples of. The original's own runtime gives 93.5 and 88.6 in the first two rows.

Phrases of one recording decide together: put ten YouTube clips of one language in a row, and 99.6 % of them are told right.
Given a choice of `ru,en`, all 109 clips were right; of `en,es,fr,de,it,pt`, 98.9 %.
Close languages remain hard: Urdu and Hindi, Norwegian and Swedish, Serbian and Croatian.

## Speed on Metal

MacBook Air M4 (24 GB, no fan). FLEURS clips in Russian end to end, the second recording in one process, the median of three runs.

| recording | language named, s | × real time | language found by itself, s | × real time |
|---:|---:|---:|---:|---:|
| 10 s | 0.031 | 323 | 0.028 | 357 |
| 30 s | 0.058 | 517 | 0.065 | 462 |
| 1 min | 0.078 | 769 | 0.104 | 577 |
| 5 min | 0.344 | 872 | 0.449 | 668 |
| 30 min | 2.13 | 846 | 3.12 | 577 |

These are figures for `--beam 1`. With the default beam half an hour takes 2.8 s (635×); the authors' runtime
takes 13.1 s with its best number of threads. From the command to the text of a 10 s clip it is 0.28 s, with the file opened and the pack unpacked.

## Speed on CUDA

NVIDIA RTX 3060 (12 GB), the same recordings and `--beam 1`. Peak card memory: 3.6 GB.

| recording | language named, s | × real time | language found by itself, s | × real time |
|---:|---:|---:|---:|---:|
| 10 s | 0.013 | 769 | 0.020 | 500 |
| 30 s | 0.031 | 968 | 0.042 | 714 |
| 1 min | 0.050 | 1200 | 0.065 | 923 |
| 5 min | 0.175 | 1714 | 0.239 | 1255 |
| 30 min | 0.985 | 1827 | 1.35 | 1335 |

## Speed on Vulkan

The same card and recordings.

| recording | language named, s | × real time | language found by itself, s | × real time |
|---:|---:|---:|---:|---:|
| 10 s | 0.018 | 556 | 0.025 | 400 |
| 30 s | 0.036 | 833 | 0.044 | 682 |
| 1 min | 0.050 | 1200 | 0.067 | 896 |
| 5 min | 0.200 | 1500 | 0.261 | 1149 |
| 30 min | 1.10 | 1639 | 1.65 | 1092 |

## Speed on the processor

MacBook Air M4 without its GPU (`CMF_GPU=0`), `--beam 1`.

| recording | language named, s | × real time | language found by itself, s | × real time |
|---:|---:|---:|---:|---:|
| 10 s | 0.043 | 233 | 0.063 | 159 |
| 30 s | 0.127 | 236 | 0.109 | 275 |
| 1 min | 0.157 | 382 | 0.207 | 290 |
| 5 min | 0.780 | 385 | 1.01 | 296 |
| 30 min | 4.58 | 393 | 6.08 | 296 |

## Accuracy

FLEURS test, the first 60 clips of each of the 94 pairs of pack and language, 5 640 clips. Word error, for languages written without spaces character
error; the mean over the pairs, %.

| | `--beam 1` | `--beam 4` |
|---|---:|---:|
| the original runtime | 16.78 | 16.37 |
| `TinyASR-all.cmf`, CUDA | 16.79 | 16.23 |
| `TinyASR-all.cmf`, processor | 16.80 | 16.26 |

## Files

`TinyASR-all.cmf` holds everything. Take a small file for a phone or when you need few languages; files of several languages
tell them apart too.

| file | languages | MB |
|---|---|---:|
| [`TinyASR-all.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-all.cmf) | **all 75 languages**, language detection | 1011.5 |
| [`TinyASR-am.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-am.cmf) | Amharic | 33.2 |
| [`TinyASR-ar.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ar.cmf) | Arabic | 32.8 |
| [`TinyASR-be.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-be.cmf) | Belarusian | 33.2 |
| [`TinyASR-bg-sr-hr-bs-sl-mk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-bg-sr-hr-bs-sl-mk.cmf) | Bulgarian, Serbian, Croatian, Bosnian, Slovenian, Macedonian | 36.8 |
| [`TinyASR-bn.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-bn.cmf) | Bengali | 32.2 |
| [`TinyASR-el.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-el.cmf) | Greek | 32.1 |
| [`TinyASR-en-es-it-pt.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-es-it-pt.cmf) | English, Spanish, Italian, Portuguese | 35.5 |
| [`TinyASR-en-fa.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-fa.cmf) | English, Persian | 33.6 |
| [`TinyASR-en-km.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-km.cmf) | English, Khmer | 33.6 |
| [`TinyASR-en-ru-uk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-ru-uk.cmf) | English, Russian, Ukrainian | 36.7 |
| [`TinyASR-fa.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-fa.cmf) | Persian | 32.2 |
| [`TinyASR-fr-de.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-fr-de.cmf) | French, German | 35.7 |
| [`TinyASR-gu-bn-pa-si-or-as.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-gu-bn-pa-si-or-as.cmf) | Gujarati, Bengali, Punjabi, Sinhala, Odia, Assamese | 38.3 |
| [`TinyASR-he.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-he.cmf) | Hebrew | 34.1 |
| [`TinyASR-hi-mr-ur.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-hi-mr-ur.cmf) | Hindi, Marathi, Urdu | 36.7 |
| [`TinyASR-hu-fi-et.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-hu-fi-et.cmf) | Hungarian, Finnish, Estonian | 37.8 |
| [`TinyASR-id-ms.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-id-ms.cmf) | Indonesian, Malay | 35.2 |
| [`TinyASR-ja.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ja.cmf) | Japanese | 35.1 |
| [`TinyASR-ka-hy.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ka-hy.cmf) | Georgian, Armenian | 36.8 |
| [`TinyASR-kk-ky.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-kk-ky.cmf) | Kazakh, Kyrgyz | 37.9 |
| [`TinyASR-ko.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ko.cmf) | Korean | 34.0 |
| [`TinyASR-ku.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ku.cmf) | Kurdish (Kurmanji, Sorani) | 36.8 |
| [`TinyASR-lt-lv.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-lt-lv.cmf) | Lithuanian, Latvian | 36.8 |
| [`TinyASR-mn.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-mn.cmf) | Mongolian | 33.2 |
| [`TinyASR-my.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-my.cmf) | Burmese | 32.1 |
| [`TinyASR-nl-sv-no-da-is-af.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-nl-sv-no-da-is-af.cmf) | Dutch, Swedish, Norwegian, Danish, Icelandic, Afrikaans | 38.3 |
| [`TinyASR-pl-cs-sk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-pl-cs-sk.cmf) | Polish, Czech, Slovak | 36.2 |
| [`TinyASR-ro-sq.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ro-sq.cmf) | Romanian, Albanian | 36.8 |
| [`TinyASR-ta-te-kn-ml.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ta-te-kn-ml.cmf) | Tamil, Telugu, Kannada, Malayalam | 38.8 |
| [`TinyASR-tg.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tg.cmf) | Tajik | 33.2 |
| [`TinyASR-th-lo.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-th-lo.cmf) | Thai, Lao | 36.8 |
| [`TinyASR-tk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tk.cmf) | Turkmen | 33.2 |
| [`TinyASR-tr-az.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tr-az.cmf) | Turkish, Azerbaijani | 35.2 |
| [`TinyASR-tt-ba.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tt-ba.cmf) | Tatar, Bashkir | 37.9 |
| [`TinyASR-uz.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-uz.cmf) | Uzbek, English | 37.6 |
| [`TinyASR-vi.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-vi.cmf) | Vietnamese | 33.1 |
| [`TinyASR-yue.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-yue.cmf) | Cantonese | 36.0 |
| [`TinyASR-zh.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-zh.cmf) | Chinese | 39.1 |

The weights are the authors' 4-bit ones, bit for bit: they are only packed closer, each pack against its nearest relative, and unpacked in
memory in 27 ms. Live streaming and the splitting of long texts into paragraphs are not here: use the original for them.

## Verify the download

```bash
shasum -a 256 -c SHA256SUMS --ignore-missing
```

## License

The model files are under the [GNU GPL 3.0 or later](https://huggingface.co/infosave/TinyASR-cmf/blob/main/LICENSE) with an
[additional permission for app stores](https://huggingface.co/infosave/TinyASR-cmf/blob/main/LICENSE-EXCEPTION.md), as the original. What was changed and where the sources are is in
[NOTICE](https://huggingface.co/infosave/TinyASR-cmf/blob/main/NOTICE.md). An application that ships these files has to respect the GPL. The models were trained by Telegram's authors
mostly on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (CC BY 3.0); voice activity is [Silero VAD](https://github.com/snakers4/silero-vad) (MIT).
The CMF format and cortiq are Apache-2.0.

## Документация на русском

[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) записывает речь на 75 языках сразу с заглавными буквами и
знаками препинания. Здесь все 38 её языковых пакетов, сеть, которая находит речь, и определение языка лежат в одном файле
[CMF](https://github.com/infosave2007/cmf) для `cortiq`, движка на Rust без Python.

- **Полчаса речи за 2,1 с на MacBook Air M4**, в 846 раз быстрее, чем она звучит. Программе авторов на том же ноутбуке
  нужно 9,0 с.
- **1011 МБ на все 75 языков** вместо 1 360 МБ в 38 сжатых пакетах, веса те же бит в бит. Один пакет отдельным файлом
  занимает 32–39 МБ.
- **Язык можно не называть.** Он определяется для каждой фразы, поэтому в записи языки могут сменять друг друга.
- **Точность та же**: средняя ошибка 16,23 % против 16,37 % у оригинала на 94 языках и вариантах.
- Metal, CUDA, Vulkan для карт любого производителя и один процессор без видеокарты.

Вверху страницы есть запись на десяти языках: языки не подсказывались, текст приведён как получился.

### Быстрый старт

```bash
cargo install cortiq-cli                         # NVIDIA: добавьте --features cuda
hf download infosave/TinyASR-cmf TinyASR-all.cmf --local-dir .
cortiq transcribe TinyASR-all.cmf meeting.wav
```

Нужен cortiq 0.9.81 или новее; эта версия скоро выйдет, а 0.9.80 эти файлы не открывает. WAV читается напрямую, mp3, m4a, ogg, видео и остальное — через `ffmpeg`.

```bash
cortiq transcribe TinyASR-all.cmf talk.mp3 --language ru          # язык известен
cortiq transcribe TinyASR-all.cmf talk.mp3 --language ru,en,kk    # один из этих, для каждой фразы
cortiq transcribe TinyASR-all.cmf talk.mp3 --out talk.srt         # субтитры
cortiq transcribe TinyASR-all.cmf a.wav b.wav --json --timestamps # слова со временем
```

Быстрее всего `--beam 1`; по умолчанию стоит 4, ошибок с ним чуть меньше.

### В браузере и для других программ

```bash
cortiq serve TinyASR-all.cmf --port 8080
```

Страница `http://localhost:8080` принимает запись, видео или микрофон. По тому же адресу работают программы, которые
понимают протокол OpenAI:

```bash
curl http://localhost:8080/v1/audio/transcriptions -F file=@talk.mp3
curl http://localhost:8080/v1/audio/transcriptions -F file=@talk.mp3 -F language=ru -F response_format=srt
```

Если не указать `language`, сервер определит язык сам. Подробнее: [документация](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.ru.md).

### Как определяется язык

В оригинале есть небольшой определитель языка: энкодер Whisper-tiny на 8 миллионов весов. Рядом с его ответом работает роутер cortiq: у каждого языка
есть своё малое подпространство, построенное только по его примерам, и побеждает язык, чьё подпространство восстанавливает
фразу с наименьшей ошибкой. На 73 языка роутер тратит 55 мкс. Обучения он не потребовал, а то, что определитель
пропускает, нашёл: киргизский верен в 50 отрывках из 60 вместо 0, одия в 56 вместо 23, курдский сорани в 50 вместо 30.

| язык определён верно, % | один определитель | один роутер | вместе, как в файле |
|---|---:|---:|---:|
| YouTube, 1 609 отрывков на 32 языках | 93,2 | 90,1 | **93,4** |
| FLEURS test, 4 066 отрывков на 68 языках | 88,0 | 95,6 | **94,4** |
| FLEURS test, роутер слышал только YouTube, 3 826 отрывков на 64 языках | 90,7 | 86,6 | **91,4** |

Примеры для роутера — другие отрывки с YouTube и набор FLEURS dev, записанный так же, как FLEURS test; последняя строка показывает, что роутер
даёт на незнакомом для него звуке. Собственная программа оригинала в первых двух строках даёт 93,5 и 88,6.

Фразы одной записи решают вместе: если поставить подряд десять отрывков YouTube на одном языке, верно определяются 99,6 % из них.
Если предложить выбор `ru,en`, верны все 109 отрывков, для `en,es,fr,de,it,pt` — 98,9 %.
Близкие языки по-прежнему трудны: урду и хинди, норвежский и шведский, сербский и хорватский.

### Скорость на Metal

MacBook Air M4 (24 ГБ, без вентилятора). Русские клипы FLEURS подряд, вторая запись в одном процессе, медиана трёх прогонов.

| запись | язык назван, с | × реального времени | язык определяется сам, с | × реального времени |
|---:|---:|---:|---:|---:|
| 10 с | 0,031 | 323 | 0,028 | 357 |
| 30 с | 0,058 | 517 | 0,065 | 462 |
| 1 мин | 0,078 | 769 | 0,104 | 577 |
| 5 мин | 0,344 | 872 | 0,449 | 668 |
| 30 мин | 2,13 | 846 | 3,12 | 577 |

Это цифры для `--beam 1`. С лучом по умолчанию полчаса занимают 2,8 с (635×); программе авторов с лучшим для неё числом потоков
нужно 13,1 с. От команды до текста записи в 10 с проходит 0,28 с вместе с открытием файла и распаковкой.

### Скорость на CUDA

NVIDIA RTX 3060 (12 ГБ), те же записи и `--beam 1`. Пик памяти карты: 3,6 ГБ.

| запись | язык назван, с | × реального времени | язык определяется сам, с | × реального времени |
|---:|---:|---:|---:|---:|
| 10 с | 0,013 | 769 | 0,020 | 500 |
| 30 с | 0,031 | 968 | 0,042 | 714 |
| 1 мин | 0,050 | 1200 | 0,065 | 923 |
| 5 мин | 0,175 | 1714 | 0,239 | 1255 |
| 30 мин | 0,985 | 1827 | 1,35 | 1335 |

### Скорость на Vulkan

Та же карта и записи.

| запись | язык назван, с | × реального времени | язык определяется сам, с | × реального времени |
|---:|---:|---:|---:|---:|
| 10 с | 0,018 | 556 | 0,025 | 400 |
| 30 с | 0,036 | 833 | 0,044 | 682 |
| 1 мин | 0,050 | 1200 | 0,067 | 896 |
| 5 мин | 0,200 | 1500 | 0,261 | 1149 |
| 30 мин | 1,10 | 1639 | 1,65 | 1092 |

### Скорость на процессоре

MacBook Air M4 без видеоядра (`CMF_GPU=0`), `--beam 1`.

| запись | язык назван, с | × реального времени | язык определяется сам, с | × реального времени |
|---:|---:|---:|---:|---:|
| 10 с | 0,043 | 233 | 0,063 | 159 |
| 30 с | 0,127 | 236 | 0,109 | 275 |
| 1 мин | 0,157 | 382 | 0,207 | 290 |
| 5 мин | 0,780 | 385 | 1,01 | 296 |
| 30 мин | 4,58 | 393 | 6,08 | 296 |

### Точность

FLEURS test, первые 60 клипов каждой из 94 пар «пакет и язык», 5 640 клипов. Ошибка по словам, для языков без пробелов — по знакам;
среднее по парам, %.

| | `--beam 1` | `--beam 4` |
|---|---:|---:|
| исходная программа | 16,78 | 16,37 |
| `TinyASR-all.cmf`, CUDA | 16,79 | 16,23 |
| `TinyASR-all.cmf`, процессор | 16,80 | 16,26 |

### Файлы

В `TinyASR-all.cmf` есть всё. Маленький файл удобен для телефона или когда нужно несколько языков; файлы на несколько языков
тоже различают их сами.

| файл | языки | МБ |
|---|---|---:|
| [`TinyASR-all.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-all.cmf) | **все 75 языков**, определение языка | 1011,5 |
| [`TinyASR-am.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-am.cmf) | амхарский | 33,2 |
| [`TinyASR-ar.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ar.cmf) | арабский | 32,8 |
| [`TinyASR-be.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-be.cmf) | белорусский | 33,2 |
| [`TinyASR-bg-sr-hr-bs-sl-mk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-bg-sr-hr-bs-sl-mk.cmf) | болгарский, сербский, хорватский, боснийский, словенский, македонский | 36,8 |
| [`TinyASR-bn.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-bn.cmf) | бенгальский | 32,2 |
| [`TinyASR-el.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-el.cmf) | греческий | 32,1 |
| [`TinyASR-en-es-it-pt.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-es-it-pt.cmf) | английский, испанский, итальянский, португальский | 35,5 |
| [`TinyASR-en-fa.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-fa.cmf) | английский, персидский | 33,6 |
| [`TinyASR-en-km.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-km.cmf) | английский, кхмерский | 33,6 |
| [`TinyASR-en-ru-uk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-ru-uk.cmf) | английский, русский, украинский | 36,7 |
| [`TinyASR-fa.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-fa.cmf) | персидский | 32,2 |
| [`TinyASR-fr-de.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-fr-de.cmf) | французский, немецкий | 35,7 |
| [`TinyASR-gu-bn-pa-si-or-as.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-gu-bn-pa-si-or-as.cmf) | гуджарати, бенгальский, панджаби, сингальский, одия, ассамский | 38,3 |
| [`TinyASR-he.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-he.cmf) | иврит | 34,1 |
| [`TinyASR-hi-mr-ur.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-hi-mr-ur.cmf) | хинди, маратхи, урду | 36,7 |
| [`TinyASR-hu-fi-et.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-hu-fi-et.cmf) | венгерский, финский, эстонский | 37,8 |
| [`TinyASR-id-ms.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-id-ms.cmf) | индонезийский, малайский | 35,2 |
| [`TinyASR-ja.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ja.cmf) | японский | 35,1 |
| [`TinyASR-ka-hy.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ka-hy.cmf) | грузинский, армянский | 36,8 |
| [`TinyASR-kk-ky.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-kk-ky.cmf) | казахский, киргизский | 37,9 |
| [`TinyASR-ko.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ko.cmf) | корейский | 34,0 |
| [`TinyASR-ku.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ku.cmf) | курдский (курманджи, сорани) | 36,8 |
| [`TinyASR-lt-lv.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-lt-lv.cmf) | литовский, латышский | 36,8 |
| [`TinyASR-mn.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-mn.cmf) | монгольский | 33,2 |
| [`TinyASR-my.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-my.cmf) | бирманский | 32,1 |
| [`TinyASR-nl-sv-no-da-is-af.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-nl-sv-no-da-is-af.cmf) | нидерландский, шведский, норвежский, датский, исландский, африкаанс | 38,3 |
| [`TinyASR-pl-cs-sk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-pl-cs-sk.cmf) | польский, чешский, словацкий | 36,2 |
| [`TinyASR-ro-sq.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ro-sq.cmf) | румынский, албанский | 36,8 |
| [`TinyASR-ta-te-kn-ml.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ta-te-kn-ml.cmf) | тамильский, телугу, каннада, малаялам | 38,8 |
| [`TinyASR-tg.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tg.cmf) | таджикский | 33,2 |
| [`TinyASR-th-lo.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-th-lo.cmf) | тайский, лаосский | 36,8 |
| [`TinyASR-tk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tk.cmf) | туркменский | 33,2 |
| [`TinyASR-tr-az.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tr-az.cmf) | турецкий, азербайджанский | 35,2 |
| [`TinyASR-tt-ba.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tt-ba.cmf) | татарский, башкирский | 37,9 |
| [`TinyASR-uz.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-uz.cmf) | узбекский, английский | 37,6 |
| [`TinyASR-vi.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-vi.cmf) | вьетнамский | 33,1 |
| [`TinyASR-yue.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-yue.cmf) | кантонский | 36,0 |
| [`TinyASR-zh.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-zh.cmf) | китайский | 39,1 |

Веса — 4-битные веса авторов, бит в бит: они лишь плотнее упакованы, каждый пакет относительно самого близкого родственника, и
распаковываются в память за 27 мс. Потокового режима и разбивки длинного текста на абзацы здесь нет: для них нужен оригинал.

### Проверка файлов

```bash
shasum -a 256 -c SHA256SUMS --ignore-missing
```

### Лицензия

Файлы модели — под [GNU GPL 3.0 или новее](https://huggingface.co/infosave/TinyASR-cmf/blob/main/LICENSE) с
[дополнительным разрешением для магазинов приложений](https://huggingface.co/infosave/TinyASR-cmf/blob/main/LICENSE-EXCEPTION.md), как и оригинал. Что изменено и где исходники, написано в
[NOTICE](https://huggingface.co/infosave/TinyASR-cmf/blob/main/NOTICE.md). Приложение, которое поставляется с этими файлами, должно соблюдать GPL. Модели обучены авторами из Telegram
в основном на [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (CC BY 3.0); речь в записи находит [Silero VAD](https://github.com/snakers4/silero-vad) (MIT).
Формат CMF и cortiq — Apache-2.0.

## 中文说明

[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) 可以转写 75 种语言的语音，并自动加上大小写和标点。这里把它的 38 个语言包、
语音活动检测网络和语言识别放进同一个 [CMF](https://github.com/infosave2007/cmf) 文件，供不依赖 Python 的 Rust 推理引擎 `cortiq` 使用。

- **MacBook Air M4 上，半小时的语音只需 2.1 秒**，比播放快 846 倍；作者的程序在同一台笔记本上需要 9.0 秒。
- **75 种语言共 1011 MB**，原来 38 个 gzip 包为 1 360 MB，权重逐位不变。单个语言包的文件为 32–39 MB。
- **无需指定语言**：逐句识别，一段录音中可以切换语言。
- **精度相同**：94 种语言及变体的平均错误率为 16.23 %，原模型为 16.37 %。
- 支持 Metal、CUDA、适用于各品牌显卡的 Vulkan，也可以只用处理器。

页面顶部有一段包含十种语言的录音：没有给出任何语言提示，文字为原样输出。

### 快速开始

```bash
cargo install cortiq-cli                         # NVIDIA：加上 --features cuda
hf download infosave/TinyASR-cmf TinyASR-all.cmf --local-dir .
cortiq transcribe TinyASR-all.cmf meeting.wav
```

需要 cortiq 0.9.81 或更高版本；该版本即将发布，0.9.80 无法打开这些文件。WAV 直接读取；mp3、m4a、ogg、视频等通过 `ffmpeg` 读取。

```bash
cortiq transcribe TinyASR-all.cmf talk.mp3 --language zh          # 已知语言
cortiq transcribe TinyASR-all.cmf talk.mp3 --language zh,en,yue   # 逐句从中选择
cortiq transcribe TinyASR-all.cmf talk.mp3 --out talk.srt         # 字幕
cortiq transcribe TinyASR-all.cmf a.wav b.wav --json --timestamps # 带时间的词
```

`--beam 1` 最快；默认值为 4，错误略少。

### 在浏览器和其他程序中使用

```bash
cortiq serve TinyASR-all.cmf --port 8080
```

打开 `http://localhost:8080`，可上传录音、视频或使用麦克风。支持 OpenAI 协议的程序使用同一地址：

```bash
curl http://localhost:8080/v1/audio/transcriptions -F file=@talk.mp3
curl http://localhost:8080/v1/audio/transcriptions -F file=@talk.mp3 -F language=zh -F response_format=srt
```

不写 `language` 时由服务器自动识别语言。详见[文档](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.zh.md)。

### 如何识别语言

原模型附带一个小型识别器：800 万权重的 Whisper-tiny 编码器。cortiq 的路由器与它一起判断：每种语言都有一个只由自己的样本构成的小子空间，
哪个子空间重建这句话的误差最小，就选哪种语言。73 种语言只需 55 微秒。它无需训练，就补上了识别器漏掉的语言：60 段中，吉尔吉斯语由 0 段正确变为 50 段，奥里亚语由 23 变为 56，索拉尼库尔德语由 30 变为 50。

| 语言识别正确率，% | 仅识别器 | 仅路由器 | 两者结合（文件中的方式） |
|---|---:|---:|---:|
| YouTube，32 种语言 1 609 段 | 93.2 | 90.1 | **93.4** |
| FLEURS test，68 种语言 4 066 段 | 88.0 | 95.6 | **94.4** |
| FLEURS test，路由器只听过 YouTube，64 种语言 3 826 段 | 90.7 | 86.6 | **91.4** |

路由器的样本是另外的 YouTube 片段和 FLEURS dev，后者的录音条件与 FLEURS test 相同；最后一行是路由器在没有样本的声音类型上的结果。
原模型自己的程序在前两行为 93.5 和 88.6。

同一录音的各句共同决定：把同一种语言的十段 YouTube 片段连在一起，99.6 % 识别正确。在 `ru,en` 中选择时 109 段全部正确；在 `en,es,fr,de,it,pt` 中为 98.9 %。
相近的语言仍然困难：乌尔都语与印地语、挪威语与瑞典语、塞尔维亚语与克罗地亚语。

### Metal 速度

MacBook Air M4（24 GB，无风扇）。FLEURS 俄语片段首尾相接，同一进程中的第二段录音，三次运行的中位数。

| 录音 | 已指定语言，秒 | × 实时 | 自动识别语言，秒 | × 实时 |
|---:|---:|---:|---:|---:|
| 10 秒 | 0.031 | 323 | 0.028 | 357 |
| 30 秒 | 0.058 | 517 | 0.065 | 462 |
| 1 分钟 | 0.078 | 769 | 0.104 | 577 |
| 5 分钟 | 0.344 | 872 | 0.449 | 668 |
| 30 分钟 | 2.13 | 846 | 3.12 | 577 |

以上为 `--beam 1` 的数字。使用默认值时半小时需要 2.8 秒（635×）；作者的程序在最佳线程数下需要 13.1 秒。10 秒的录音从运行命令到得到文字共
0.28 秒，包括打开文件和解包。

### CUDA 速度

NVIDIA RTX 3060（12 GB），相同的录音，`--beam 1`。显存峰值：3.6 GB。

| 录音 | 已指定语言，秒 | × 实时 | 自动识别语言，秒 | × 实时 |
|---:|---:|---:|---:|---:|
| 10 秒 | 0.013 | 769 | 0.020 | 500 |
| 30 秒 | 0.031 | 968 | 0.042 | 714 |
| 1 分钟 | 0.050 | 1200 | 0.065 | 923 |
| 5 分钟 | 0.175 | 1714 | 0.239 | 1255 |
| 30 分钟 | 0.985 | 1827 | 1.35 | 1335 |

### Vulkan 速度

同一张卡，相同的录音。

| 录音 | 已指定语言，秒 | × 实时 | 自动识别语言，秒 | × 实时 |
|---:|---:|---:|---:|---:|
| 10 秒 | 0.018 | 556 | 0.025 | 400 |
| 30 秒 | 0.036 | 833 | 0.044 | 682 |
| 1 分钟 | 0.050 | 1200 | 0.067 | 896 |
| 5 分钟 | 0.200 | 1500 | 0.261 | 1149 |
| 30 分钟 | 1.10 | 1639 | 1.65 | 1092 |

### 处理器速度

MacBook Air M4，不使用 GPU（`CMF_GPU=0`），`--beam 1`。

| 录音 | 已指定语言，秒 | × 实时 | 自动识别语言，秒 | × 实时 |
|---:|---:|---:|---:|---:|
| 10 秒 | 0.043 | 233 | 0.063 | 159 |
| 30 秒 | 0.127 | 236 | 0.109 | 275 |
| 1 分钟 | 0.157 | 382 | 0.207 | 290 |
| 5 分钟 | 0.780 | 385 | 1.01 | 296 |
| 30 分钟 | 4.58 | 393 | 6.08 | 296 |

### 精度

FLEURS test，94 个“语言包与语言”组合各取前 60 段，共 5 640 段。按词计算错误率，不用空格书写的语言按字计算；各组合的平均值，%。

| | `--beam 1` | `--beam 4` |
|---|---:|---:|
| 原程序 | 16.78 | 16.37 |
| `TinyASR-all.cmf`，CUDA | 16.79 | 16.23 |
| `TinyASR-all.cmf`，处理器 | 16.80 | 16.26 |

### 文件

`TinyASR-all.cmf` 包含全部内容。用于手机或只需要少数语言时可选小文件；含多种语言的小文件同样能自动区分语言。

| 文件 | 语言 | MB |
|---|---|---:|
| [`TinyASR-all.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-all.cmf) | **全部 75 种语言**，语言识别 | 1011.5 |
| [`TinyASR-am.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-am.cmf) | 阿姆哈拉语 | 33.2 |
| [`TinyASR-ar.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ar.cmf) | 阿拉伯语 | 32.8 |
| [`TinyASR-be.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-be.cmf) | 白俄罗斯语 | 33.2 |
| [`TinyASR-bg-sr-hr-bs-sl-mk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-bg-sr-hr-bs-sl-mk.cmf) | 保加利亚语、塞尔维亚语、克罗地亚语、波斯尼亚语、斯洛文尼亚语、马其顿语 | 36.8 |
| [`TinyASR-bn.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-bn.cmf) | 孟加拉语 | 32.2 |
| [`TinyASR-el.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-el.cmf) | 希腊语 | 32.1 |
| [`TinyASR-en-es-it-pt.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-es-it-pt.cmf) | 英语、西班牙语、意大利语、葡萄牙语 | 35.5 |
| [`TinyASR-en-fa.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-fa.cmf) | 英语、波斯语 | 33.6 |
| [`TinyASR-en-km.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-km.cmf) | 英语、高棉语 | 33.6 |
| [`TinyASR-en-ru-uk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-en-ru-uk.cmf) | 英语、俄语、乌克兰语 | 36.7 |
| [`TinyASR-fa.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-fa.cmf) | 波斯语 | 32.2 |
| [`TinyASR-fr-de.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-fr-de.cmf) | 法语、德语 | 35.7 |
| [`TinyASR-gu-bn-pa-si-or-as.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-gu-bn-pa-si-or-as.cmf) | 古吉拉特语、孟加拉语、旁遮普语、僧伽罗语、奥里亚语、阿萨姆语 | 38.3 |
| [`TinyASR-he.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-he.cmf) | 希伯来语 | 34.1 |
| [`TinyASR-hi-mr-ur.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-hi-mr-ur.cmf) | 印地语、马拉地语、乌尔都语 | 36.7 |
| [`TinyASR-hu-fi-et.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-hu-fi-et.cmf) | 匈牙利语、芬兰语、爱沙尼亚语 | 37.8 |
| [`TinyASR-id-ms.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-id-ms.cmf) | 印尼语、马来语 | 35.2 |
| [`TinyASR-ja.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ja.cmf) | 日语 | 35.1 |
| [`TinyASR-ka-hy.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ka-hy.cmf) | 格鲁吉亚语、亚美尼亚语 | 36.8 |
| [`TinyASR-kk-ky.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-kk-ky.cmf) | 哈萨克语、吉尔吉斯语 | 37.9 |
| [`TinyASR-ko.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ko.cmf) | 韩语 | 34.0 |
| [`TinyASR-ku.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ku.cmf) | 库尔德语（库尔曼吉、索拉尼） | 36.8 |
| [`TinyASR-lt-lv.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-lt-lv.cmf) | 立陶宛语、拉脱维亚语 | 36.8 |
| [`TinyASR-mn.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-mn.cmf) | 蒙古语 | 33.2 |
| [`TinyASR-my.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-my.cmf) | 缅甸语 | 32.1 |
| [`TinyASR-nl-sv-no-da-is-af.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-nl-sv-no-da-is-af.cmf) | 荷兰语、瑞典语、挪威语、丹麦语、冰岛语、南非荷兰语 | 38.3 |
| [`TinyASR-pl-cs-sk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-pl-cs-sk.cmf) | 波兰语、捷克语、斯洛伐克语 | 36.2 |
| [`TinyASR-ro-sq.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ro-sq.cmf) | 罗马尼亚语、阿尔巴尼亚语 | 36.8 |
| [`TinyASR-ta-te-kn-ml.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-ta-te-kn-ml.cmf) | 泰米尔语、泰卢固语、卡纳达语、马拉雅拉姆语 | 38.8 |
| [`TinyASR-tg.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tg.cmf) | 塔吉克语 | 33.2 |
| [`TinyASR-th-lo.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-th-lo.cmf) | 泰语、老挝语 | 36.8 |
| [`TinyASR-tk.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tk.cmf) | 土库曼语 | 33.2 |
| [`TinyASR-tr-az.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tr-az.cmf) | 土耳其语、阿塞拜疆语 | 35.2 |
| [`TinyASR-tt-ba.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-tt-ba.cmf) | 鞑靼语、巴什基尔语 | 37.9 |
| [`TinyASR-uz.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-uz.cmf) | 乌兹别克语、英语 | 37.6 |
| [`TinyASR-vi.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-vi.cmf) | 越南语 | 33.1 |
| [`TinyASR-yue.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-yue.cmf) | 粤语 | 36.0 |
| [`TinyASR-zh.cmf`](https://huggingface.co/infosave/TinyASR-cmf/resolve/main/TinyASR-zh.cmf) | 中文 | 39.1 |

权重就是作者的 4 位权重，逐位一致：只是相对最接近的语言包压缩得更紧，并在 27 毫秒内解包到内存。这里没有实时流式识别和长文本分段，需要时请使用原项目。

### 校验文件

```bash
shasum -a 256 -c SHA256SUMS --ignore-missing
```

### 许可

模型文件与原模型一样采用 [GNU GPL 3.0 或更高版本](https://huggingface.co/infosave/TinyASR-cmf/blob/main/LICENSE)，并附有[应用商店附加许可](https://huggingface.co/infosave/TinyASR-cmf/blob/main/LICENSE-EXCEPTION.md)。改动内容和源代码位置见
[NOTICE](https://huggingface.co/infosave/TinyASR-cmf/blob/main/NOTICE.md)。随附这些文件的应用必须遵守 GPL。模型由 Telegram 的作者训练，数据主要来自
[YODAS v3](https://huggingface.co/datasets/espnet/yodas3)（CC BY 3.0）；语音活动检测为 [Silero VAD](https://github.com/snakers4/silero-vad)（MIT）。CMF 格式和 cortiq 采用 Apache-2.0。
