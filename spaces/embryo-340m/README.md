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

[Live demo](https://infosave-embryo-340m.hf.space/) · [Benchmarks](https://infosave-embryo-340m.hf.space/#measured) · [FCD explorer](https://infosave-embryo-340m.hf.space/#roles) · [Model & weights](https://huggingface.co/infosave/Embryo-340M-cmf)

Change four numbers, run the 340M model and inspect what happened. **Embryo chooses the tool and arguments; cortiq computes.** Try a sum, pick the longest log or count files larger than 2,692 bytes. File listings are synthetic. The model receives an English task, not the expected answer. Terminal calls are suggestions only; no shell commands are executed.

- **Live**: Tools Q8_2f on CPU, cortiq 0.9.39, greedy decoding. A demo passes only with a matching executed table call, result **and** final answer. The original 83 examples (Set R, BFCL, IFEval, EN/RU) were selected from previously solved cases. They are not a benchmark estimate. Chat is experimental. Do not send secrets.
- **Number changes**: 23/24 in one local macOS CPU run; eight variations per fixed question, seed 3402026. Not a test of unseen phrasing. The recorded miss selected the wrong row name. Open a case from Benchmarks and run it again. [All 24 rows](https://huggingface.co/spaces/infosave/embryo-340m/blob/main/probe_results.json).
- **FCD replay**: two small optional trained heads score 80 saved inputs when the correct topic is provided. Scored on the server and cached. No new text encoder or action execution. [Download and verify](https://huggingface.co/infosave/Embryo-340M-cmf/tree/main/roles).
- **Comparisons**: author measurements vs SmolLM2, published Qwen and Granite context (different protocols), and a separate supervised Hermes memory experiment. Hermes is **not** running in this Space. [Methods and counters](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md).

![Embryo-340M O(1) against SmolLM2-360M: 8K context, MacBook Air M4 24 GB, q8_2f](https://huggingface.co/spaces/infosave/embryo-340m/resolve/main/assets/embryo_o1_demo_en.gif)

## Русский

Поменяйте числа и посмотрите, какую операцию и строки выбрала Embryo. Движок считает, а сервер проверяет вызов и ответ отдельно. Пример с ошибкой можно повторить из раздела «Бенчмарки». На 24 вариантах трёх фиксированных вопросов локально прошли 23. Это проверка смены чисел, не понимания любых формулировок. Запрос к модели в демо — на английском. Команды терминала не запускаются.

В «Модулях FCD» можно посмотреть 80 решений и ошибки двух обученных модулей. Тема дана, входы заранее рассчитаны. Сравнение со SmolLM2, опубликованные результаты Qwen и Granite и лабораторный опыт с памятью Hermes отделены от живого запуска. 83 теста — отобранные ранее решённые примеры. Не отправляйте секреты.

![Embryo-340M O(1) против SmolLM2-360M: контекст 8K, MacBook Air M4 24 ГБ, q8_2f](https://huggingface.co/spaces/infosave/embryo-340m/resolve/main/assets/embryo_o1_demo_ru.gif)

## 中文

修改四个数字，检查模型选择的工具、参数和引擎返回的结果。演示使用英文提示，不执行终端命令。本地 CPU 的三个固定问题共 24 组数字，23 组通过；这并不代表对新措辞的泛化。可在评测页重新运行错误案例。83 个测试是此前答对过的示例。请勿提交敏感信息。

FCD 页面展示两个已训练模块对 80 个固定向量的实际判断和错误，主题已知。SmolLM2 的作者测量、Qwen 和 Granite 的论文数据与 Hermes 的受监督实验均为存档结果，不是在线模型的即时结果。

![Embryo-340M O(1) 对比 SmolLM2-360M：8K 上下文，MacBook Air M4 24 GB，q8_2f](https://huggingface.co/spaces/infosave/embryo-340m/resolve/main/assets/embryo_o1_demo_zh.gif)

## Reproduce

The [pinned release](https://huggingface.co/infosave/Embryo-340M-cmf/tree/dc57083c8b4742cd586b0197011ab89f1eadc0de) and executable are checked by SHA-256 in Docker. Build from this directory. The asset script hydrates missing fixtures if using the GitHub checkout; the HF Space already has the tests and vendored IFEval package. No login needed.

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
