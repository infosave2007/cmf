---
title: Embryo-340M Tool Lab
emoji: 🌱
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
short_description: Edit a table, inspect real tool calls and compare benchmarks
license: apache-2.0
models:
  - infosave/Embryo-340M-cmf
tags:
  - cmf
  - cortiq
  - embryo
  - small-model
  - function-calling
  - constant-memory
  - resonance-routing
  - task-router
---

# Embryo-340M · Tool Lab

[English](#english) · [**Русский**](#русский) · [**简体中文**](#中文)

## English

[Live demo](https://infosave-embryo-340m.hf.space/) · [Benchmarks](https://infosave-embryo-340m.hf.space/#measured) · [FCD explorer](https://infosave-embryo-340m.hf.space/#roles) · [Model & weights](https://huggingface.co/infosave/Embryo-340M-cmf)

Change four numbers, run the 340M model and inspect what happened. **Embryo chooses the tool and arguments; cortiq computes.** Try a sum, pick the longest log or count files larger than 2,692 bytes. File listings are synthetic. The model receives an English task, not the expected answer. Terminal calls are suggestions only; no shell commands are executed.

- **Live**: Tools Q8_2f on CPU, cortiq 0.9.39, greedy decoding. A demo passes only with a matching executed table call, result **and** final answer. The original 83 examples (Set R, BFCL, IFEval, EN/RU) were selected from previously solved cases. They are not a benchmark estimate. Chat is experimental. Do not send secrets.
- **Chat**: chips and typed messages use the same path. Up to seven completed exchanges fit in the current request (32 KiB total, 1,500 characters per message). The UI shows how many were sent. Incomplete streams and tool-only output are not saved as answers. A new dialog clears this in-page history. Having the right context does not guarantee a correct reply.
- **Number changes**: 23/24 in one local macOS CPU run; eight variations per fixed question, seed 3402026. Not a test of unseen phrasing. The recorded miss selected the wrong row name. Open a case from Benchmarks and run it again. [All 24 rows](https://huggingface.co/spaces/infosave/embryo-340m/blob/main/probe_results.json).
- **FCD replay**: two small optional trained heads score 80 saved inputs when the correct topic is provided. Scored on the server and cached. No new text encoder or action execution. [Download and verify](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.md).
- **Comparisons**: author measurements vs SmolLM2, published Qwen and Granite context (different protocols), and a separate supervised Hermes memory experiment. Hermes is **not** running in this Space. [Methods and counters](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md).

![MetaTool: choosing a tool and declining a call](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/benchmarks-v2.png)

![Embryo-340M O(1) against SmolLM2-360M: 8K context, MacBook Air M4 24 GB, q8_2f](https://huggingface.co/spaces/infosave/embryo-340m/resolve/main/assets/embryo_o1_demo_en.gif)

### Reproduce

The [pinned release](https://huggingface.co/infosave/Embryo-340M-cmf/tree/fadc5fdec4ea78d014a811175ec3938e5cbbb7ea) and executable are checked by SHA-256 in Docker. Build from this directory. The asset script hydrates missing fixtures if using the GitHub checkout; the HF Space already has the tests and vendored IFEval package. No login needed.

```sh
python3 sync_assets.py
python3 sync_assets.py --check
python3 -m unittest test_probes
(cd roles && python3 -m unittest test_roles)
docker build --platform linux/amd64 -t embryo-tool-lab .
docker run --rm -p 127.0.0.1:7860:7860 embryo-tool-lab
# In another terminal, after /api/health reports ready:
python3 evaluate_probes.py --port 7860
```

The UI exposes only the public test view. POST /api/probe accepts a JSON object with exactly three keys: `{"probe":"sum","values":[542,391,272,220],"lang":"en"}`. Operations are sum, max (returns the file name), count. Values are integers 1–9999 for db, debug, mail and boot, in that order. `lang` is en, ru or zh. GET /api/roles returns the scored fixtures. GET /benchmarks.json and /probe_results.json return **recorded** results.

## Русский

[English](#english) · [**Русский**](#русский) · [**简体中文**](#中文)

[Демо](https://infosave-embryo-340m.hf.space/?lang=ru) · [Бенчмарки](https://infosave-embryo-340m.hf.space/?lang=ru#measured) · [Модули FCD](https://infosave-embryo-340m.hf.space/?lang=ru#roles) · [Модель и веса](https://huggingface.co/infosave/Embryo-340M-cmf#русский)

Поменяйте четыре числа и запустите модель на 340 млн параметров. **Embryo выбирает инструмент и аргументы, cortiq считает.** Сложите число строк в двух журналах, найдите файл с наибольшим числом строк или посчитайте файлы размером более 2692 байт. Данные вымышлены. Модель получает задание на английском без эталонного ответа. Команды терминала остаются предложениями и не выполняются.

- **Живой запуск.** Tools Q8_2f на CPU, cortiq 0.9.39, жадное декодирование. Для успеха нужны верный вызов table с правильными аргументами, верный результат движка и окончательный ответ. 83 исходных примера (Set R, BFCL, IFEval на английском и русском) выбраны из ранее решённых. Это не оценка на всём тесте. Чат экспериментальный. Не отправляйте секреты.
- **Чат.** Кнопки и ввод с клавиатуры работают одинаково. В запрос входит до семи завершённых пар реплик (32 КиБ на запрос, 1500 символов на сообщение). Под ответом видно, сколько пар передано. Оборванные ответы и предложения вызова не попадают в историю. «Новый диалог» очищает историю на странице. Наличие контекста не гарантирует правильный ответ.
- **Новые числа.** Локально на CPU macOS пройдены 23/24 проверки. По восемь вариантов на три неизменные формулировки, зерно 3402026. В единственном промахе выбрано неверное имя строки. Откройте пример из «Бенчмарков» и повторите. [Все 24 случая](https://huggingface.co/spaces/infosave/embryo-340m/blob/main/probe_results.json).
- **Модули FCD.** Два обученных модуля оценивают 80 сохранённых входов при известной теме. Сервер кеширует вычисленные результаты. Новый текст не кодируется, инструменты не запускаются. [Скачать и проверить](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.ru.md).
- **Сравнения.** Авторские измерения со SmolLM2, опубликованные данные Qwen и Granite с другой методикой, отдельный опыт с памятью Hermes под контролем оператора. В Space **не запущен Hermes**. [Методика и результаты](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.ru.md).

![MetaTool: выбор инструмента и обоснованный отказ](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/benchmarks-v2_ru.png)

![Embryo-340M O(1) против SmolLM2-360M: контекст 8K, MacBook Air M4 24 ГБ, q8_2f](https://huggingface.co/spaces/infosave/embryo-340m/resolve/main/assets/embryo_o1_demo_ru.gif)

### Как повторить

Docker проверяет [зафиксированную версию модели](https://huggingface.co/infosave/Embryo-340M-cmf/tree/fadc5fdec4ea78d014a811175ec3938e5cbbb7ea) и исполняемый файл по SHA-256. Собирайте из этого каталога. В копии с GitHub скрипт загрузит недостающие материалы. В HF Space уже есть наборы тестов и пакет IFEval. Вход в аккаунт не требуется.

```sh
python3 sync_assets.py
python3 sync_assets.py --check
python3 -m unittest test_probes
(cd roles && python3 -m unittest test_roles)
docker build --platform linux/amd64 -t embryo-tool-lab .
docker run --rm -p 127.0.0.1:7860:7860 embryo-tool-lab
# В другом терминале, когда /api/health сообщит о готовности:
python3 evaluate_probes.py --port 7860
```

Интерфейс показывает открытые данные теста. POST /api/probe принимает ровно три поля: `{"probe":"sum","values":[542,391,272,220],"lang":"ru"}`. Режимы: sum — сумма, max — имя файла, count — количество. Четыре целых числа от 1 до 9999 для db, debug, mail и boot в указанном порядке. Значение `lang` — en, ru или zh. GET /api/roles возвращает решения для фиксированных входов. GET /benchmarks.json и /probe_results.json возвращают **архивные** результаты.

## 中文

[English](#english) · [**Русский**](#русский) · [**简体中文**](#中文)

[现场演示](https://infosave-embryo-340m.hf.space/?lang=zh) · [评测](https://infosave-embryo-340m.hf.space/?lang=zh#measured) · [FCD 实验](https://infosave-embryo-340m.hf.space/?lang=zh#roles) · [模型与权重](https://huggingface.co/infosave/Embryo-340M-cmf#中文)

改动四个数字，运行这个 3.4 亿参数的模型。**Embryo 选择工具和参数，cortiq 负责计算。** 可以把两个日志文件的行数相加，找出行数最多的文件，或统计大于 2692 字节的文件数。文件列表为模拟数据，模型只接收英文任务，不会收到标准答案。终端命令只是建议，不会执行。

- **现场运行。** CPU 上的 Tools Q8_2f，cortiq 0.9.39，贪心解码。只有实际执行的 table 调用、参数、引擎结果与最终答案全部正确才算通过。原有的 83 个英俄示例（Set R、BFCL、IFEval）选自过去答对的样本，不代表完整评测分数。对话为实验功能，请勿提交敏感信息。
- **对话。** 示例按钮和手动输入使用同一路径。当前请求最多携带七轮完整问答，整个请求不超过 32 KiB，每条消息不超过 1500 个字符。回复下方显示实际发送的轮数。中断的回复和工具提议不会写入历史。新对话清除页面中的历史。提供上下文不保证答案正确。
- **数字变化。** 本地 macOS CPU 的一次测试通过 23/24。三个固定问题各八组数字，种子 3402026，未测试新措辞。唯一的失败选错了行名。可以在评测页打开并重跑。[全部 24 条记录](https://huggingface.co/spaces/infosave/embryo-340m/blob/main/probe_results.json)。
- **FCD 复现。** 两个已训练的小模块在主题已知时对 80 个固定输入打分，结果在服务器缓存。不编码新文本，不执行工具。[下载和验证](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.zh.md)。
- **对比。** 作者与 SmolLM2 的对比、来自不同协议的 Qwen 和 Granite 论文结果、单独的人工监督 Hermes 记忆实验。Space **没有运行 Hermes**。[方法与结果](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.zh.md)。

![MetaTool：工具选择与拒绝调用](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/benchmarks-v2_zh.png)

![Embryo-340M O(1) 对比 SmolLM2-360M：8K 上下文，MacBook Air M4 24 GB，q8_2f](https://huggingface.co/spaces/infosave/embryo-340m/resolve/main/assets/embryo_o1_demo_zh.gif)

### 复现方法

Docker 用 SHA-256 校验[固定版本的模型](https://huggingface.co/infosave/Embryo-340M-cmf/tree/fadc5fdec4ea78d014a811175ec3938e5cbbb7ea)及可执行文件。请在本目录下构建。GitHub 副本中缺少的测试资源由脚本下载，HF Space 已包含测试集和 IFEval 包。无需登录。

```sh
python3 sync_assets.py
python3 sync_assets.py --check
python3 -m unittest test_probes
(cd roles && python3 -m unittest test_roles)
docker build --platform linux/amd64 -t embryo-tool-lab .
docker run --rm -p 127.0.0.1:7860:7860 embryo-tool-lab
# 在另一个终端中等待 /api/health 显示就绪后再执行：
python3 evaluate_probes.py --port 7860
```

界面只提供公开测试视图。POST /api/probe 接受恰好三个字段：`{"probe":"sum","values":[542,391,272,220],"lang":"zh"}`。操作为 sum（求和）、max（返回文件名）或 count（计数）。四个整数按 db、debug、mail、boot 排列，范围 1–9999。`lang` 为 en、ru 或 zh。GET /api/roles 返回固定输入的评分。GET /benchmarks.json 和 /probe_results.json 返回**存档结果**。
