---
title: Embryo-340M Tool Lab
emoji: 🌱
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
short_description: Tables in plain words and live Hermes Agent tool chains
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

[Live demo](https://infosave-embryo-340m.hf.space/) · [Benchmarks](https://infosave-embryo-340m.hf.space/#measured) · [Which quantity](https://infosave-embryo-340m.hf.space/#roles) · [Model & weights](https://huggingface.co/infosave/Embryo-340M-cmf)

Ask a question about a table in your own words, in English or Russian, and change any number. **Embryo reads the question; cortiq computes.** Everything runs from one 1,049 MB model file.

- **Table memory**: four ready topics (theatres, schools, hotels, orchards) with 60 methods, each taught with one English question. A question with an extra condition is not answered; a word the topic does not know is named, with an offer of the plain wording when the model could read the question.
- **Teach your own**: name the columns in English and Russian, ask one question, confirm what the model understood. The method is written into a temporary copy of the file (about 300 bytes), and a new process answers in the other language. Copies are deleted after 15 minutes. Do not enter private data.
- **Which quantity**: 80 recorded questions on topics the skill was not trained on. 63 right, 4 wrong, 13 not answered. The DTG-MA skill is a 245 KB mask inside the file; the weights do not change. [How it works](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/FIELD.md).
- **Hermes Agent**: ten whole held-out conversations of Hermes Agent with its own system prompt (about 3,200 tokens) and tools. Press Run live and every model step is computed here and compared with the recorded right step; the tool results are the ones Hermes's own functions returned on a real folder, and nothing is run or written here. They were picked from the 32 of 73 conversations that went right at every step on this CPU build. On 300 held-out steps the lane writes 267 calls exactly; on 160 unseen tasks with real files it finished 12 alone and wrote an unwanted change in 90, so give it read-only tools or confirm every write.

**Tool calls.** Change four numbers and inspect the call. Try a sum, pick the longest log or count files larger than 2,692 bytes. File listings are synthetic. The model receives an English task, not the expected answer. Terminal calls are suggestions only; no shell commands are executed.

- **Live**: Q8_2f on CPU, cortiq 0.9.60, greedy decoding. A demo passes only with a matching executed table call, result **and** final answer. The original 83 examples (Set R, BFCL, IFEval, EN/RU) were selected from previously solved cases. They are not a benchmark estimate. Chat is experimental. Do not send secrets.
- **Chat**: chips and typed messages use the same path. Each question goes to the model on its own (up to 1,500 characters); “Follow up” under an answer sends that question and answer with the next message. Incomplete streams and tool-only output cannot be followed up.
- **Number changes**: 23/24 in one local macOS CPU run; eight variations per fixed question, seed 3402026. Not a test of unseen phrasing. The recorded miss selected the wrong row name. Open a case from Benchmarks and run it again. [All 24 rows](https://huggingface.co/spaces/infosave/embryo-340m/blob/main/probe_results.json).
- **Comparisons**: author measurements vs SmolLM2, published Qwen and Granite context (different protocols), and a separate supervised Hermes memory experiment. Hermes is **not** running in this Space. [Methods and counters](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md).

![MetaTool: choosing a tool and declining a call](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/benchmarks-v2.png)

![Embryo-340M O(1) against SmolLM2-360M: 8K context, MacBook Air M4 24 GB, q8_2f](https://huggingface.co/spaces/infosave/embryo-340m/resolve/main/assets/embryo_o1_demo_en.gif)

### Reproduce

The [pinned release](https://huggingface.co/infosave/Embryo-340M-cmf/tree/c84e80d4cff19e776066b647c3448445550e7524) and executable are checked by SHA-256 in Docker. Build from this directory. The asset script hydrates missing fixtures if using the GitHub checkout; the HF Space already has the tests and vendored IFEval package. No login needed.

```sh
python3 sync_assets.py
python3 sync_assets.py --check
python3 -m unittest test_probes test_tablebook
(cd roles && python3 -m unittest test_roles)
docker build --platform linux/amd64 -t embryo-tool-lab .
docker run --rm -p 127.0.0.1:7860:7860 embryo-tool-lab
# In another terminal, after /api/health reports ready:
python3 evaluate_probes.py --port 7860
```

The UI exposes only the public test view. POST /api/probe accepts a JSON object with exactly three keys: `{"probe":"sum","values":[542,391,272,220],"lang":"en"}`. Operations are sum, max (returns the file name), count. Values are integers 1–9999 for db, debug, mail and boot, in that order. `lang` is en, ru or zh. POST /api/table accepts `{"topic":"school","question":"…","rows":[{"id":"North","a":24,"b":22}]}`; topics are theatre, school, hotel and orchard. GET /quantity80.json, /benchmarks.json and /probe_results.json return **recorded** results.

## Русский

[English](#english) · [**Русский**](#русский) · [**简体中文**](#中文)

[Демо](https://infosave-embryo-340m.hf.space/?lang=ru) · [Бенчмарки](https://infosave-embryo-340m.hf.space/?lang=ru#measured) · [Какая величина](https://infosave-embryo-340m.hf.space/?lang=ru#roles) · [Модель и веса](https://huggingface.co/infosave/Embryo-340M-cmf#русский)

Задайте вопрос о таблице своими словами, по-русски или по-английски, и меняйте любые числа. **Embryo читает вопрос, cortiq считает.** Всё работает из одного файла модели, 1 049 МБ.

- **Память таблиц.** Четыре готовые темы (театры, школы, отели, сады), 60 действий, каждому научили одним английским вопросом. На вопрос с лишним условием ответа не будет. Незнакомое слово модель назовёт, а если вопрос удалось прочитать, предложит обычную формулировку.
- **Научите своей таблице.** Назовите колонки по-английски и по-русски, задайте один вопрос и подтвердите, что модель поняла верно. Действие записывается во временную копию файла (около 300 байт), и новый процесс отвечает на другом языке. Копии удаляются через 15 минут. Не вводите личные данные.
- **Какая величина.** 80 записанных вопросов на темы, которых навык не видел при обучении: 63 верно, 4 неверно, 13 без ответа. Навык DTG-MA это маска на 245 КБ внутри файла, веса не меняются. [Как это устроено](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/FIELD.md).
- **Hermes Agent.** Десять целых отложенных разговоров Hermes Agent с его собственным системным промптом (около 3 200 токенов) и инструментами. Нажмите «Запустить», и каждый шаг модели посчитается здесь и сравнится с записанным верным шагом. Результаты инструментов вернули собственные функции Hermes на настоящей папке; здесь ничего не запускается и не записывается. Примеры выбраны из 32 разговоров из 73, которые на этой сборке для процессора прошли верно на каждом шаге. На 300 отложенных шагах ветка пишет 267 вызовов точно; на 160 незнакомых задачах с настоящими файлами она сама довела до конца 12 и в 90 записала ненужное изменение, поэтому давайте ей инструменты только для чтения или подтверждайте каждую запись.

**Вызовы инструментов.** Поменяйте четыре числа и посмотрите на вызов. Сложите число строк в двух журналах, найдите файл с наибольшим числом строк или посчитайте файлы размером более 2692 байт. Данные вымышлены. Модель получает задание на английском без эталонного ответа. Команды терминала остаются предложениями и не выполняются.

- **Живой запуск.** Q8_2f на CPU, cortiq 0.9.60, жадное декодирование. Для успеха нужны верный вызов table с правильными аргументами, верный результат движка и окончательный ответ. 83 исходных примера (Set R, BFCL, IFEval на английском и русском) выбраны из ранее решённых. Это не оценка на всём тесте. Чат экспериментальный. Не отправляйте секреты.
- **Чат.** Кнопки и ввод с клавиатуры работают одинаково. В запрос входит до семи завершённых пар реплик (32 КиБ на запрос, 1500 символов на сообщение). Под ответом видно, сколько пар передано. Оборванные ответы и предложения вызова не попадают в историю. «Новый диалог» очищает историю на странице. Наличие контекста не гарантирует правильный ответ.
- **Новые числа.** Локально на CPU macOS пройдены 23/24 проверки. По восемь вариантов на три неизменные формулировки, зерно 3402026. В единственном промахе выбрано неверное имя строки. Откройте пример из «Бенчмарков» и повторите. [Все 24 случая](https://huggingface.co/spaces/infosave/embryo-340m/blob/main/probe_results.json).
- **Сравнения.** Авторские измерения со SmolLM2, опубликованные данные Qwen и Granite с другой методикой, отдельный опыт с памятью Hermes под контролем оператора. В Space **не запущен Hermes**. [Методика и результаты](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.ru.md).

![MetaTool: выбор инструмента и обоснованный отказ](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/benchmarks-v2_ru.png)

![Embryo-340M O(1) против SmolLM2-360M: контекст 8K, MacBook Air M4 24 ГБ, q8_2f](https://huggingface.co/spaces/infosave/embryo-340m/resolve/main/assets/embryo_o1_demo_ru.gif)

### Как повторить

Docker проверяет [зафиксированную версию модели](https://huggingface.co/infosave/Embryo-340M-cmf/tree/c84e80d4cff19e776066b647c3448445550e7524) и исполняемый файл по SHA-256. Собирайте из этого каталога. В копии с GitHub скрипт загрузит недостающие материалы. В HF Space уже есть наборы тестов и пакет IFEval. Вход в аккаунт не требуется.

```sh
python3 sync_assets.py
python3 sync_assets.py --check
python3 -m unittest test_probes test_tablebook
(cd roles && python3 -m unittest test_roles)
docker build --platform linux/amd64 -t embryo-tool-lab .
docker run --rm -p 127.0.0.1:7860:7860 embryo-tool-lab
# В другом терминале, когда /api/health сообщит о готовности:
python3 evaluate_probes.py --port 7860
```

Интерфейс показывает открытые данные теста. POST /api/probe принимает ровно три поля: `{"probe":"sum","values":[542,391,272,220],"lang":"ru"}`. Режимы: sum — сумма, max — имя файла, count — количество. Четыре целых числа от 1 до 9999 для db, debug, mail и boot в указанном порядке. Значение `lang` — en, ru или zh. POST /api/table принимает `{"topic":"school","question":"…","rows":[{"id":"North","a":24,"b":22}]}`; темы: theatre, school, hotel, orchard. GET /quantity80.json, /benchmarks.json и /probe_results.json возвращают **архивные** результаты.

## 中文

[English](#english) · [**Русский**](#русский) · [**简体中文**](#中文)

[现场演示](https://infosave-embryo-340m.hf.space/?lang=zh) · [评测](https://infosave-embryo-340m.hf.space/?lang=zh#measured) · [哪个量](https://infosave-embryo-340m.hf.space/?lang=zh#roles) · [模型与权重](https://huggingface.co/infosave/Embryo-340M-cmf#中文)

用自己的话（英语或俄语）询问表格，并可修改任何数字。**Embryo 理解问题，cortiq 负责计算。** 全部由一个 1,049 MB 的模型文件完成。

- **表格记忆。** 四个现成主题（剧院、学校、酒店、果园），共 60 种方法，每种只用一个英文问题教会。带有额外条件的问题不会作答；遇到不认识的词会指出来，若仍能读懂问题，则给出常规问法供选择。
- **教它你自己的表格。** 用英语和俄语写出列名，提一个问题，确认模型的理解。方法会写入文件的临时副本（约 300 字节），随后新进程用另一种语言回答。副本 15 分钟后删除。请勿输入私人数据。
- **哪个量。** 80 个已记录的问题，主题均未用于训练该技能：63 个正确，4 个错误，13 个未作答。DTG-MA 技能是文件内 245 KB 的掩码，权重不变。[工作原理](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/FIELD.md)。
- **Hermes Agent。** 十个完整的 Hermes Agent 留出对话，使用它自己的系统提示词（约 3,200 个 token）和工具。点击“实时运行”，模型的每一步都在这里计算，并与录制的正确步骤比较；工具结果是 Hermes 自己的函数在真实文件夹上返回的，这里不运行也不写入任何东西。这些示例选自在本 CPU 版本上每一步都正确的 32 个对话（共 73 个）。在 300 个留出步骤中，该分支有 267 个调用完全正确；在 160 个使用真实文件的新任务中，它独立完成 12 个，并在 90 个中写入了不需要的修改，因此请只给它只读工具，或确认每一次写入。

**工具调用。** 改动四个数字并查看调用过程。可以把两个日志文件的行数相加，找出行数最多的文件，或统计大于 2692 字节的文件数。文件列表为模拟数据，模型只接收英文任务，不会收到标准答案。终端命令只是建议，不会执行。

- **现场运行。** CPU 上的 Q8_2f，cortiq 0.9.60，贪心解码。只有实际执行的 table 调用、参数、引擎结果与最终答案全部正确才算通过。原有的 83 个英俄示例（Set R、BFCL、IFEval）选自过去答对的样本，不代表完整评测分数。对话为实验功能，请勿提交敏感信息。
- **对话。** 示例按钮和手动输入使用同一路径。当前请求最多携带七轮完整问答，整个请求不超过 32 KiB，每条消息不超过 1500 个字符。回复下方显示实际发送的轮数。中断的回复和工具提议不会写入历史。新对话清除页面中的历史。提供上下文不保证答案正确。
- **数字变化。** 本地 macOS CPU 的一次测试通过 23/24。三个固定问题各八组数字，种子 3402026，未测试新措辞。唯一的失败选错了行名。可以在评测页打开并重跑。[全部 24 条记录](https://huggingface.co/spaces/infosave/embryo-340m/blob/main/probe_results.json)。
- **对比。** 作者与 SmolLM2 的对比、来自不同协议的 Qwen 和 Granite 论文结果、单独的人工监督 Hermes 记忆实验。Space **没有运行 Hermes**。[方法与结果](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.zh.md)。

![MetaTool：工具选择与拒绝调用](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/benchmarks-v2_zh.png)

![Embryo-340M O(1) 对比 SmolLM2-360M：8K 上下文，MacBook Air M4 24 GB，q8_2f](https://huggingface.co/spaces/infosave/embryo-340m/resolve/main/assets/embryo_o1_demo_zh.gif)

### 复现方法

Docker 用 SHA-256 校验[固定版本的模型](https://huggingface.co/infosave/Embryo-340M-cmf/tree/c84e80d4cff19e776066b647c3448445550e7524)及可执行文件。请在本目录下构建。GitHub 副本中缺少的测试资源由脚本下载，HF Space 已包含测试集和 IFEval 包。无需登录。

```sh
python3 sync_assets.py
python3 sync_assets.py --check
python3 -m unittest test_probes test_tablebook
(cd roles && python3 -m unittest test_roles)
docker build --platform linux/amd64 -t embryo-tool-lab .
docker run --rm -p 127.0.0.1:7860:7860 embryo-tool-lab
# 在另一个终端中等待 /api/health 显示就绪后再执行：
python3 evaluate_probes.py --port 7860
```

界面只提供公开测试视图。POST /api/probe 接受恰好三个字段：`{"probe":"sum","values":[542,391,272,220],"lang":"zh"}`。操作为 sum（求和）、max（返回文件名）或 count（计数）。四个整数按 db、debug、mail、boot 排列，范围 1–9999。`lang` 为 en、ru 或 zh。POST /api/table 接受 `{"topic":"school","question":"…","rows":[{"id":"North","a":24,"b":22}]}`，主题为 theatre、school、hotel 和 orchard。GET /quantity80.json、/benchmarks.json 和 /probe_results.json 返回**存档结果**。
