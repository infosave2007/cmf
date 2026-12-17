"use strict";
const ASSETS = "https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/";
const DEMO = "https://huggingface.co/spaces/infosave/embryo-340m/resolve/main/assets/embryo_o1_demo_";

// Measured on the release files (tools files cortiq 0.9.39, alpha files 0.9.27; speed on the previous weights of the same
// shape, perplexity and quality on the 11.12 weights): file, size, M4 GPU decode, M4 CPU decode, perplexity on one text.
const FILES = [
  ["embryo-340m-alpha-tools-f16.cmf", "1,322 MB", "245", "174", "22.89"],
  ["embryo-340m-alpha-tools-q8_2f.cmf", "672 MB", "323", "225", "22.95"],
  ["embryo-340m-alpha-f16.cmf", "685 MB", "234", "137", "22.89"],
  ["embryo-340m-alpha-q8_2f.cmf", "348 MB", "324", "192", "22.95"],
];
const QUALITY = [
  ["IFEval, prompt strict", "7.95", "24.77"],
  ["IFEval, instruction strict", "11.51", "38.61"],
  ["BFCL v4, 1298 calls", "25.65", "37.75"],
  ["BFCL v4, live", "12.79", "27.91"],
  ["BFCL v4, irrelevance", "2.08", "73.75"],
  ["BFCL v4, simple Python", "47.50", "43.75"],
  ["Set R, 362 agent tasks", "123", "137"],
  ["Set R, table tasks", "40 / 40", "39 / 40"],
];

const T = {
  en: {
    alpha: "test alpha",
    tagline: "A 340-million-parameter model in its own architecture and file format, born from scratch and trained as the command core of an agent: it calls tools, fetches reference cards and leaves exact arithmetic to the engine.",
    note: "Test alpha. This is an early working version of a model built entirely on the technologies of Oleg Kirichenko: architecture, file format, router, runtime and trainer. It is small and still learning: it is strong at formats and tool calls, weak at facts and long reasoning.",
    feats: [
      ["Memory does not grow", "20.1 MB of state per sequence at any context length; the whole process grows by 6 MB from 512 to 131,072 tokens."],
      ["The engine computes", "calc and table run inside cortiq; the model only says what to compute. 39 of 40 table tasks."],
      ["Quick-access cards", "lookup fetches a reference card, the model fills its template and proposes a command; NONE when no card fits."],
      ["Function calls", "OpenAI-format tool calls: BFCL v4 37.8 %, and a plain answer when no tool fits; a router sends tool requests to a task trained over the frozen core."],
    ],
    linkModel: "Model", tabTests: "Tests", tabChat: "Chat", tabHow: "How it works", tabMeasured: "Measured",
    loading: "The model is loading, it takes a few seconds.",
    runAll: "Run all tests", stop: "Stop", download: "Download results (JSON)",
    filterAll: "All", filterMissed: "Missed only",
    testsFoot: "Every case runs here and now, in the prompt format of the measured runs, greedy, and is graded on the server by the same checkers: the call matcher of BFCL, Google's IFEval checker, the agent loop of Set R with the engine's own calc and table. The cases are examples the model solves in the measured runs; the totals over the full sets are on the Benchmarks tab. This Space runs on a free 2-core CPU: speed here is not the speed of a GPU.",
    placeholder: "Ask in English or Russian: a question, some code, a JSON answer…",
    send: "Send", reset: "New dialog",
    chatFoot: "English and Russian (Russian answers are short and less reliable): the alpha was trained for agent work, and free chat is its weakest side. Greedy decoding, up to 320 tokens; the text in grey is the model's reasoning. Check facts.",
    chatEmpty: "Ask something, or start with an example above.",
    capDemo: "Embryo-340M with an O(1) state against SmolLM2-360M with a KV cache: 8K context, MacBook Air M4 24 GB, q8_2f, real answers streamed as recorded locally with cortiq. 20.1 MB per sequence against 336 MB (16.7× less), 293 against 93 tok/s (3.1× faster: 4,688 against 1,488 tokens in 16 s).",
    capMemory: "Memory and speed against the context length, measured on a fanless MacBook Air M4. The KV-cache line is calculated.",
    capTools: "The engine computes, the model decides: exact numbers come from calc and table, commands from reference cards.",
    capArch: "One token through the network: 12 gated-delta mixers, 4 bounded anchors, one of 4 experts chosen by resonance in every layer.",
    mSpeed: "Files and speed", mFile: "File", mSize: "Size", mGpu: "M4 GPU, tok/s", mCpu: "M4 CPU, tok/s", mQual: "Perplexity",
    mSpeedNote: "Decode on a short prompt, MacBook Air 15″ (Apple M4, 24 GB, fanless); GPU with CMF_EMBRYO_RESIDENT=1, CPU with CMF_GPU=0; tools files with cortiq 0.9.39, alpha files with 0.9.27. The tools files carry the core and the tools task with its router; the alpha files are the core alone. Speed was measured on the previous weights of the same shape. Perplexity: the same 4,096 tokens of English text for every file. This Space runs the tools q8_2f file; the quality numbers below are measured on the tools f16 file.",
    mQuality: "Quality, greedy decoding", mCheck: "Check", mBase: "Base", mAlpha: "Alpha",
    mQualityNote: "Base: the same network after 37.5 B tokens of pre-training. Alpha: + 0.56 B tokens of continued pre-training with more Russian text, full-model instruction and tool training and one round of reinforcement on its own verified answers. Part of the IFEval gain comes from training dialogues of the same instruction types. GPQA and MMLU-Pro stay at chance level: knowledge is not the strength of a 340M model.",
    mVs: "Next to SmolLM2-360M-Instruct",
    mVsNote: "Speed and memory: cortiq 0.9.27, both q8_2f files, MacBook Air 15″ (Apple M4, 24 GB, fanless), GPU, median of three. BFCL: SmolLM2's q8_2f file through the same prompt format and checker (its f16 file does no better on the first 110 tasks). Set R, IFEval and the knowledge tests: both f16 files in one harness; IFEval with Google's checker (SmolLM2's card gives 41.0 from lighteval), knowledge tests as cloze (acc_norm). SmolLM2 is ahead on knowledge and IFEval: it read 105 times more text.",
    vs: [
      ["Parameters", "340 M (170 M active)", "362 M"],
      ["Pre-training text, tokens", "38.1 B", "4 T"],
      ["Compared context", "512–8,192", "512–8,192"],
      ["Memory per sequence at 8,192 tokens", "20.1 MB, at any length", "336 MB, growing"],
      ["Whole process, 512 → 8,192 tokens", "1.12 → 1.12 GB", "0.34 → 2.52 GB"],
      ["Decode at 512 tokens, tok/s", "321", "146"],
      ["Decode at 8,192 tokens, tok/s", "293", "93"],
      ["BFCL v4, 1,298 calls", "37.8", "12.6"],
      ["BFCL v4, simple Python", "43.8", "1.8"],
      ["BFCL v4, live simple", "27.9", "0.4"],
      ["Set R, 362 agent tasks with cards and engine tools", "137", "11"],
      ["IFEval, prompt and instruction strict", "31.7", "38.5"],
      ["ARC-Easy, acc_norm", "38.6", "49.1"],
      ["ARC-Challenge, acc_norm", "24.2", "34.0"],
      ["MMLU, acc_norm", "26.8", "32.0"],
      ["HellaSwag, acc_norm", "31.9", "56.7"],
    ],
    mPatents: "Technologies and U.S. patent applications", mMethod: "Method", mWhat: "What it does here", mApp: "Application", mFiled: "Filed",
    mLimits: "Apache-2.0. Patent applications filed with the USPTO, not granted patents. Titles and the patent grant: PATENTS.md in the repository.",
    footer: "Embryo-340M · test alpha · Apache-2.0 · runs on cortiq",
    pass: "passed", miss: "missed", of: "of", cases: "cases", run: "Run",
    results: "Results", sPassed: "passed", sMissed: "missed", sTime: "median time", sSpeed: "speed on this CPU",
    task: "Task", answer: "Answer", expected: "accepted", got: "got", reasoning: "reasoning",
    lThink: "the model thinks", lCall: "the model calls", lCards: "the reference store returns", lEngine: "the engine computes", lAnswer: "answer",
    lInstr: "instructions", lCalls: "calls", lTools: "tools offered",
    you: "You", model: "Embryo",
    busy: "The Space is busy, try again in a moment.", failed: "The request failed",
    sets: {
      agent: ["Engine tools and cards", "Agent tasks of Set R: table and calc in the engine, lookup of reference cards, a terminal command preview."],
      bfcl: ["Function calls", "BFCL v4: Python and live APIs, several tools, parallel calls, and requests no tool fits."],
      ifeval: ["Instructions", "IFEval: a JSON-only answer, forbidden words, all lowercase — checked by Google's checker."],
      ru_agent: ["Agent tasks in Russian", "The same Set R tasks asked in Russian: table and calc in the engine, reference cards via lookup, a terminal command preview."],
      ru_bfcl: ["Function calls in Russian", "BFCL v4 questions asked in Russian: the right function with the right arguments, or no call when no tool fits."],
      ru_ifeval: ["Instructions in Russian", "IFEval RU, the Russian IFEval: a JSON-only answer, no commas, a title in << >>, a P.S. — checked by Google's checker."],
    },
    examples: ["What is the capital of France?", "Write a Python function that returns the factorial of n.", "Return a JSON object with the fields city and country for Paris.", "Write a Python function that reverses a string."],
    patents: [
      ["Resonance routing", "Picks one of 4 experts per token and layer by the smallest reconstruction error in the expert's subspace; no learned gate.", "No. 19/452,440", "January 19, 2026"],
      ["Unified execution", "One CMF file: weights, tokenizer, chat template, router descriptors; the engine runs the tools inside the completion.", "No. 19/731,402", "July 6, 2026"],
      ["Constant-memory streaming attention", "Gated delta mixers and bounded anchors: 20.1 MB of state at any context length, no growing KV cache.", "No. 19/738,763", "July 13, 2026"],
    ],
  },
  ru: {
    alpha: "тестовая альфа",
    tagline: "Модель на 340 миллионов параметров в собственной архитектуре и формате файла, рождена с нуля и обучена как командное ядро агента: вызывает инструменты, берёт справочные карточки и оставляет точную арифметику движку.",
    note: "Тестовая альфа-версия. Это ранний рабочий вариант модели, полностью основанной на технологиях Олега Кириченко: архитектура, формат файла, роутер, рантайм и обучение. Модель маленькая и ещё учится: сильна в форматах и вызовах инструментов, слаба в фактах и длинных рассуждениях.",
    feats: [
      ["Память не растёт", "20,1 МБ состояния на последовательность при любой длине контекста; весь процесс прибавляет 6 МБ от 512 до 131 072 токенов."],
      ["Считает движок", "calc и table выполняются внутри cortiq, модель только говорит, что посчитать. 39 из 40 табличных задач."],
      ["Карточки быстрого доступа", "lookup приносит справочную карточку, модель заполняет шаблон и предлагает команду; NONE, если карточки нет."],
      ["Вызовы функций", "Вызовы в формате OpenAI: BFCL v4 37,8 %, и обычный ответ, если инструмента нет; роутер отправляет запросы с инструментами в задачу, обученную поверх замороженного ядра."],
    ],
    linkModel: "Модель", tabTests: "Тесты", tabChat: "Чат", tabHow: "Как устроена", tabMeasured: "Измерения",
    loading: "Модель загружается, это займёт несколько секунд.",
    runAll: "Запустить все тесты", stop: "Остановить", download: "Скачать результаты (JSON)",
    filterAll: "Все", filterMissed: "Только промахи",
    testsFoot: "Каждый случай выполняется здесь и сейчас, в формате промптов измеренных прогонов, жадно, и проверяется на сервере теми же проверщиками: сравнение вызовов BFCL, проверщик IFEval от Google, цикл агента Set R со встроенными calc и table движка. Здесь собраны примеры, которые модель решает в измеренных прогонах; итоги по полным наборам — на вкладке «Бенчмарки». Space работает на бесплатном CPU с 2 ядрами: скорость здесь не скорость GPU.",
    placeholder: "Спросите по-английски или по-русски: вопрос, код, ответ в JSON…",
    send: "Отправить", reset: "Новый диалог",
    chatFoot: "По-английски и по-русски (русские ответы короче и менее надёжны): альфа обучена для работы агента, свободный чат — её самая слабая сторона. Жадное декодирование, до 320 токенов; серым — рассуждение модели. Факты проверяйте.",
    chatEmpty: "Задайте вопрос или начните с примера выше.",
    capDemo: "Embryo-340M с состоянием O(1) против SmolLM2-360M с KV-кэшем: контекст 8K, MacBook Air M4 24 ГБ, q8_2f, потоковый вывод реальных ответов, снятых локально через cortiq. 20,1 МБ на последовательность против 336 МБ (в 16,7 раза меньше), 293 против 93 ток/с (в 3,1 раза быстрее: 4 688 против 1 488 токенов за 16 с).",
    capMemory: "Память и скорость против длины контекста, измерено на MacBook Air M4 без вентилятора. Линия KV-кэша — расчёт.",
    capTools: "Считает движок, решает модель: точные числа дают calc и table, команды — справочные карточки.",
    capArch: "Один токен через сеть: 12 миксеров с дельта-правилом, 4 ограниченных якоря, в каждом слое один из 4 экспертов выбран резонансом.",
    mSpeed: "Файлы и скорость", mFile: "Файл", mSize: "Размер", mGpu: "GPU M4, ток/с", mCpu: "CPU M4, ток/с", mQual: "Перплексия",
    mSpeedNote: "Декод на коротком промпте, MacBook Air 15″ (Apple M4, 24 ГБ, без вентилятора); GPU с CMF_EMBRYO_RESIDENT=1, CPU с CMF_GPU=0; файлы tools — cortiq 0.9.39, файлы alpha — 0.9.27. Файлы tools несут ядро и задачу tools с роутером, файлы alpha — только ядро. Скорость измерена на прежних весах той же формы. Перплексия — на одних и тех же 4096 токенах английского текста для всех файлов. Этот Space работает на файле tools q8_2f; числа качества ниже измерены на файле tools f16.",
    mQuality: "Качество, жадное декодирование", mCheck: "Проверка", mBase: "База", mAlpha: "Альфа",
    mQualityNote: "База — та же сеть после 37,5 млрд токенов предобучения. Альфа — плюс 0,56 млрд токенов дообучения с бо́льшим количеством русского текста, полное обучение инструкциям и инструментам и один раунд подкрепления на собственных проверенных ответах. Часть прироста IFEval дают обучающие диалоги тех же типов инструкций. GPQA и MMLU-Pro остаются на уровне случайного выбора: знания — не сильная сторона модели на 340M.",
    mVs: "Рядом со SmolLM2-360M-Instruct",
    mVsNote: "Скорость и память: cortiq 0.9.27, оба файла q8_2f, MacBook Air 15″ (Apple M4, 24 ГБ, без вентилятора), GPU, медиана трёх. BFCL: файл q8_2f модели SmolLM2 через тот же формат промпта и ту же проверку (её f16 на первых 110 задачах не лучше). Набор R, IFEval и тесты знаний: оба файла f16 в одном харнессе; IFEval — проверщиком Google (в карточке SmolLM2 — 41,0 по lighteval), тесты знаний — cloze (acc_norm). В знаниях и IFEval впереди SmolLM2: она прочитала в 105 раз больше текста.",
    vs: [
      ["Параметры", "340 млн (170 млн активных)", "362 млн"],
      ["Текст предобучения, токенов", "38,1 млрд", "4 трлн"],
      ["Контекст в сравнении", "512–8192", "512–8192"],
      ["Память на последовательность при 8192 токенах", "20,1 МБ при любой длине", "336 МБ и растёт"],
      ["Весь процесс, 512 → 8192 токенов", "1,12 → 1,12 ГБ", "0,34 → 2,52 ГБ"],
      ["Декод на 512 токенах, ток/с", "321", "146"],
      ["Декод на 8192 токенах, ток/с", "293", "93"],
      ["BFCL v4, 1298 вызовов", "37,8", "12,6"],
      ["BFCL v4, простой Python", "43,8", "1,8"],
      ["BFCL v4, живые простые", "27,9", "0,4"],
      ["Набор R, 362 агентские задачи с карточками и инструментами движка", "137", "11"],
      ["IFEval, строгая по промптам и инструкциям", "31,7", "38,5"],
      ["ARC-Easy, acc_norm", "38,6", "49,1"],
      ["ARC-Challenge, acc_norm", "24,2", "34,0"],
      ["MMLU, acc_norm", "26,8", "32,0"],
      ["HellaSwag, acc_norm", "31,9", "56,7"],
    ],
    mPatents: "Технологии и заявки на патенты США", mMethod: "Метод", mWhat: "Что делает здесь", mApp: "Заявка", mFiled: "Подана",
    mLimits: "Apache-2.0. Заявки на патенты, поданные в USPTO, а не выданные патенты. Названия и патентная лицензия: PATENTS.md в репозитории.",
    footer: "Embryo-340M · тестовая альфа · Apache-2.0 · работает на cortiq",
    pass: "пройден", miss: "промах", of: "из", cases: "кейсов", run: "Запустить",
    results: "Результаты", sPassed: "пройдено", sMissed: "промахов", sTime: "медиана времени", sSpeed: "скорость на этом CPU",
    task: "Задача", answer: "Ответ", expected: "принимается", got: "получено", reasoning: "рассуждение",
    lThink: "модель думает", lCall: "модель вызывает", lCards: "справочник возвращает", lEngine: "движок считает", lAnswer: "ответ",
    lInstr: "инструкции", lCalls: "вызовы", lTools: "доступные инструменты",
    you: "Вы", model: "Embryo",
    busy: "Space занят, попробуйте через минуту.", failed: "Запрос не удался",
    sets: {
      agent: ["Инструменты движка и карточки", "Задачи агента Set R: table и calc в движке, справочные карточки через lookup, предложение команды без выполнения."],
      bfcl: ["Вызовы функций", "BFCL v4: Python и живые API, несколько инструментов, параллельные вызовы и запросы, к которым инструмента нет."],
      ifeval: ["Инструкции", "IFEval: ответ только в JSON, запрещённые слова, всё строчными — проверяет проверщик Google."],
      ru_agent: ["Задачи агента по-русски", "Те же задачи Set R, но запрос на русском: table и calc в движке, справочные карточки через lookup, предложение команды без выполнения."],
      ru_bfcl: ["Вызовы функций по-русски", "Вопросы BFCL v4 на русском: нужная функция с нужными аргументами или ни одного вызова, если инструмента нет."],
      ru_ifeval: ["Инструкции на русском", "IFEval RU, русская версия IFEval: ответ только в JSON, без запятых, заголовок в << >>, P.S. — проверяет проверщик Google."],
    },
    examples: ["Сколько будет 17 плюс 25?", "Сколько будет 12 умножить на 7?", "Если у меня было 5 яблок и я съел 2, сколько осталось?", "Верни JSON с полями city и country для Москвы."],
    patents: [
      ["Резонансная маршрутизация", "Для каждого токена и слоя выбирает одного из 4 экспертов по наименьшей ошибке реконструкции в его подпространстве; без обучаемого гейта.", "№ 19/452,440", "19 января 2026"],
      ["Единое исполнение", "Один файл CMF: веса, токенизатор, шаблон чата, дескрипторы роутера; движок выполняет инструменты прямо внутри генерации.", "№ 19/731,402", "6 июля 2026"],
      ["Потоковое внимание с постоянной памятью", "Миксеры с дельта-правилом и ограниченные якоря: 20,1 МБ состояния при любой длине контекста, без растущего KV-кэша.", "№ 19/738,763", "13 июля 2026"],
    ],
  },
  zh: {
    alpha: "测试 alpha",
    tagline: "一个 3.4 亿参数的模型，采用自有架构和文件格式，从零训练，作为智能体的命令核心：调用工具、获取参考卡片，并把精确算术交给引擎。",
    note: "测试 alpha 版。这是一个早期可用版本，完全基于 Oleg Kirichenko 的技术：架构、文件格式、路由器、运行时和训练器。模型很小，仍在学习：擅长格式和工具调用，不擅长事实和长推理。",
    feats: [
      ["内存不增长", "每个序列 20.1 MB 状态，与上下文长度无关；从 512 到 131072 个 token，整个进程只增加 6 MB。"],
      ["引擎负责计算", "calc 和 table 在 cortiq 内部执行，模型只说明要算什么。40 道表格题答对 39 道。"],
      ["快速参考卡片", "lookup 取回参考卡片，模型填写模板并建议命令；没有合适卡片时回答 NONE。"],
      ["函数调用", "OpenAI 格式的工具调用：BFCL v4 37.8%，没有合适工具时直接回答；路由器把工具请求交给在冻结核心之上训练的任务。"],
    ],
    linkModel: "模型", tabTests: "测试", tabChat: "对话", tabHow: "工作原理", tabMeasured: "实测",
    loading: "模型正在加载，需要几秒钟。",
    runAll: "运行全部测试", stop: "停止", download: "下载结果（JSON）",
    filterAll: "全部", filterMissed: "仅未通过",
    testsFoot: "每个用例都在此时此地运行，使用实测时的提示格式和贪心解码，并在服务器上用相同的检查器评分：BFCL 的调用匹配、Google 的 IFEval 检查器、Set R 智能体循环及引擎自带的 calc 和 table。这里是模型在实测中能解决的示例；完整数据集的总分见“评测”页。本 Space 运行在免费的 2 核 CPU 上：这里的速度不是 GPU 的速度。",
    placeholder: "请用英文或俄文提问：问题、代码或 JSON 回答……",
    send: "发送", reset: "新对话",
    chatFoot: "英文和俄文（俄文回答较短、可靠性较低）：alpha 版为智能体工作而训练，自由对话是它最弱的一面。贪心解码，最多 320 个 token；灰色文字是模型的推理。请核实事实。",
    chatEmpty: "提一个问题，或从上面的示例开始。",
    capDemo: "Embryo-340M（O(1) 状态）对比 SmolLM2-360M（KV 缓存）：8K 上下文，MacBook Air M4 24 GB，q8_2f，流式播放用 cortiq 在本地录制的真实回答。每条序列 20.1 MB 对比 336 MB（小 16.7 倍），293 对比 93 tok/s（快 3.1 倍：16 秒内 4,688 对比 1,488 个 token）。",
    capMemory: "内存和速度与上下文长度的关系，在无风扇的 MacBook Air M4 上实测。KV 缓存线为计算值。",
    capTools: "引擎负责计算，模型负责决策：精确数字来自 calc 和 table，命令来自参考卡片。",
    capArch: "一个 token 穿过网络：12 个门控 delta 混合层、4 个有界锚点层，每层由共振从 4 个专家中选一个。",
    mSpeed: "文件与速度", mFile: "文件", mSize: "大小", mGpu: "M4 GPU，tok/s", mCpu: "M4 CPU，tok/s", mQual: "困惑度",
    mSpeedNote: "短提示下的解码速度，MacBook Air 15″（Apple M4，24 GB，无风扇）；GPU 使用 CMF_EMBRYO_RESIDENT=1，CPU 使用 CMF_GPU=0；tools 文件用 cortiq 0.9.39，alpha 文件用 0.9.27。tools 文件包含核心以及带路由器的 tools 任务；alpha 文件只有核心。速度在形状相同的先前权重上测得。困惑度：所有文件使用相同的 4096 个英文 token。本 Space 运行 tools q8_2f 文件；下面的质量数字在 tools f16 文件上测得。",
    mQuality: "质量，贪心解码", mCheck: "检查", mBase: "基座", mAlpha: "Alpha",
    mQualityNote: "基座：同一网络在 375 亿 token 预训练之后。Alpha：再加上 5.6 亿 token 的继续预训练（更多俄文文本）、全模型指令与工具训练，以及在自身已验证答案上的一轮强化。IFEval 的部分提升来自同类指令的训练对话。GPQA 和 MMLU-Pro 仍处于随机水平：知识不是 340M 模型的强项。",
    mVs: "与 SmolLM2-360M-Instruct 对比",
    mVsNote: "速度与内存：cortiq 0.9.27，两者均为 q8_2f 文件，MacBook Air 15″（Apple M4，24 GB，无风扇），GPU，三次取中位数。BFCL：SmolLM2 的 q8_2f 文件使用相同的提示格式和判定器（其 f16 文件在前 110 个任务上并不更好）。R 集、IFEval 与知识测试：两者均为 f16 文件，同一评测框架；IFEval 用 Google 的检查器（SmolLM2 模型卡中 lighteval 给出 41.0），知识测试为 cloze（acc_norm）。SmolLM2 在知识与 IFEval 上领先：它读过的文本多 105 倍。",
    vs: [
      ["参数", "3.4 亿（激活 1.7 亿）", "3.62 亿"],
      ["预训练文本，token", "381 亿", "4 万亿"],
      ["对比的上下文", "512–8192", "512–8192"],
      ["8,192 token 时每条序列的内存", "20.1 MB，任意长度相同", "336 MB，持续增长"],
      ["整个进程，512 → 8,192 token", "1.12 → 1.12 GB", "0.34 → 2.52 GB"],
      ["512 token 时解码，tok/s", "321", "146"],
      ["8,192 token 时解码，tok/s", "293", "93"],
      ["BFCL v4，1,298 次调用", "37.8", "12.6"],
      ["BFCL v4，简单 Python", "43.8", "1.8"],
      ["BFCL v4，live simple", "27.9", "0.4"],
      ["R 集，362 个带卡片与引擎工具的智能体任务", "137", "11"],
      ["IFEval，提示级与指令级严格", "31.7", "38.5"],
      ["ARC-Easy，acc_norm", "38.6", "49.1"],
      ["ARC-Challenge，acc_norm", "24.2", "34.0"],
      ["MMLU，acc_norm", "26.8", "32.0"],
      ["HellaSwag，acc_norm", "31.9", "56.7"],
    ],
    mPatents: "技术与美国专利申请", mMethod: "方法", mWhat: "在此的作用", mApp: "申请号", mFiled: "提交日期",
    mLimits: "Apache-2.0。已向 USPTO 提交的专利申请，并非已授权专利。名称和专利授权见仓库中的 PATENTS.md。",
    footer: "Embryo-340M · 测试 alpha · Apache-2.0 · 运行于 cortiq",
    pass: "通过", miss: "未通过", of: "/", cases: "用例", run: "运行",
    results: "结果", sPassed: "通过", sMissed: "未通过", sTime: "中位时间", sSpeed: "此 CPU 上的速度",
    task: "任务", answer: "回答", expected: "可接受", got: "得到", reasoning: "推理",
    lThink: "模型思考", lCall: "模型调用", lCards: "参考库返回", lEngine: "引擎计算", lAnswer: "回答",
    lInstr: "指令", lCalls: "调用", lTools: "可用工具",
    you: "你", model: "Embryo",
    busy: "Space 正忙，请稍后再试。", failed: "请求失败",
    sets: {
      agent: ["引擎工具与卡片", "Set R 智能体任务：引擎中的 table 和 calc，通过 lookup 获取参考卡片，仅预览终端命令。"],
      bfcl: ["函数调用", "BFCL v4：Python 与真实 API、多个工具、并行调用，以及没有合适工具的请求。"],
      ifeval: ["指令遵循", "IFEval：只用 JSON 回答、禁用词、全部小写——由 Google 的检查器判定。"],
      ru_agent: ["俄语智能体任务", "同样的 Set R 任务，用俄语提问：引擎中的 table 和 calc，通过 lookup 获取参考卡片，仅预览终端命令。"],
      ru_bfcl: ["俄语函数调用", "用俄语提问的 BFCL v4 问题：选对函数、填对参数；没有合适工具时不调用。"],
      ru_ifeval: ["俄语指令遵循", "IFEval RU（俄语版 IFEval）：只用 JSON 回答、不用逗号、标题放在 << >> 中、附 P.S.——由 Google 的检查器判定。"],
    },
    examples: ["What is the capital of France?", "Write a Python function that returns the factorial of n.", "Return a JSON object with the fields city and country for Paris.", "Write a Python function that reverses a string."],
    patents: [
      ["共振路由", "对每个 token 和每一层，按专家子空间中的最小重构误差从 4 个专家中选一个；没有可学习的门控。", "No. 19/452,440", "2026 年 1 月 19 日"],
      ["统一执行", "一个 CMF 文件：权重、分词器、对话模板、路由描述；引擎在生成过程中直接执行工具。", "No. 19/731,402", "2026 年 7 月 6 日"],
      ["恒定内存流式注意力", "门控 delta 混合层和有界锚点：任意上下文长度下 20.1 MB 状态，没有增长的 KV 缓存。", "No. 19/738,763", "2026 年 7 月 13 日"],
    ],
  },
};

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
let lang = "en";
const t = (k) => T[lang][k];

function storedLang() {
  try { return localStorage.getItem("embryo340-lang"); } catch (e) { return null; }
}
function detectLang() {
  const requested = new URLSearchParams(location.search).get("lang");
  if (["ru", "zh", "en"].includes(requested)) return requested;
  const saved = storedLang();
  if (T[saved]) return saved;
  const n = (navigator.language || "en").slice(0, 2);
  return T[n] ? n : "en";
}

// ---- tests

const state = { sets: [], results: {}, selected: null, filter: "all", running: false, stopAsked: false, ready: false };

async function runCase(set, c) {
  const t0 = performance.now();
  const res = await fetch("api/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ set: set.id, id: c.id }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || t("failed"));
  return { case: c, ...data, ms: performance.now() - t0 };
}

function totals() {
  let done = 0, ok = 0, miss = 0, tokens = 0, secs = 0;
  const all = [];
  for (const s of state.sets) {
    for (const r of state.results[s.id] || []) {
      done++;
      if (r.ok) ok++; else miss++;
      all.push(r.ms);
      tokens += r.tokens || 0;
      secs += r.seconds || 0;
    }
  }
  return { done, ok, miss, all, speed: secs ? tokens / secs : null };
}

const median = (xs) => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
};
const fmtMs = (v) => (v === null ? "–" : v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(1)} s`);

// The Russian sets (ru_agent, ru_bfcl, ru_ifeval) have the same case shape as their English sets.
function kindOf(set) {
  return set.id.replace(/^ru_/, "");
}

function caseText(set, c) {
  const k = kindOf(set);
  if (k === "agent") return c.task || "";
  if (k === "bfcl") return c.question || "(no question)";
  return c.user || "";
}

function drawSets() {
  const box = $("sets");
  box.replaceChildren();
  for (const s of state.sets) {
    const [name, desc] = T[lang].sets[s.id];
    const results = state.results[s.id] || [];
    const card = el("div", "set" + (state.selected === s.id ? " on" : ""));
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    card.onclick = () => { state.selected = s.id; draw(); };
    card.onkeydown = (e) => { if (e.key === "Enter") { state.selected = s.id; draw(); } };
    card.appendChild(el("h3", "", name));
    card.appendChild(el("p", "", desc));
    const score = el("div", "score");
    score.textContent = results.length ? `${results.filter((r) => r.ok).length}` : "–";
    score.appendChild(el("small", "", results.length ? ` ${t("of")} ${results.length}` : ` · ${t("cases")}: ${s.cases.length}`));
    card.appendChild(score);
    const m = el("div", "meter");
    const f = el("div");
    f.style.width = `${(100 * results.length) / s.cases.length}%`;
    m.appendChild(f);
    card.appendChild(m);
    const run = el("button", "", t("run"));
    run.disabled = state.running || !state.ready;
    run.onclick = (e) => { e.stopPropagation(); runSets([s]); };
    card.appendChild(run);
    box.appendChild(card);
  }
}

function drawStats() {
  const tot = totals();
  const box = $("stats");
  box.hidden = tot.done === 0;
  box.replaceChildren();
  const add = (v, label) => {
    const d = el("div", "stat");
    d.appendChild(el("b", "", v));
    d.appendChild(el("span", "", label));
    box.appendChild(d);
  };
  add(String(tot.ok), t("sPassed"));
  add(String(tot.miss), t("sMissed"));
  add(fmtMs(median(tot.all)), t("sTime"));
  add(tot.speed ? `${Math.round(tot.speed)} tok/s` : "–", t("sSpeed"));
  $("download").disabled = tot.done === 0;
}

function step(kind, label, text) {
  const d = el("div", `step ${kind}`);
  d.appendChild(el("span", "lbl", label));
  d.appendChild(document.createTextNode(text));
  return d;
}

function detailOf(set, r) {
  const d = el("div", "detail");
  const left = el("div");
  left.appendChild(el("div", "who", t("task")));
  left.appendChild(el("div", "say", caseText(set, r.case)));
  const right = el("div", "steps");
  if (kindOf(set) === "agent") {
    for (const st of r.steps || []) {
      if (st.kind === "think") right.appendChild(step("think", t("lThink"), st.text));
      else if (st.kind === "call") right.appendChild(step("call", t("lCall"), `${st.name} ${JSON.stringify(st.arguments)}`));
      else if (st.kind === "cards") right.appendChild(step("cards", t("lCards"), st.text));
      else if (st.kind === "engine") right.appendChild(step("engine", t("lEngine"), `${st.name} ${JSON.stringify(st.arguments)} → ${st.result}`));
      else right.appendChild(step("answer", t("lAnswer"), st.text));
    }
    const kv = el("dl", "kv");
    kv.appendChild(el("dt", "", t("expected")));
    kv.appendChild(el("dd", "mono", r.case.accept.join("  |  ")));
    right.appendChild(kv);
  } else {
    if (kindOf(set) === "bfcl") {
      left.appendChild(el("div", "who", t("lTools")));
      left.appendChild(el("div", "say mono", r.case.functions.map((f) => f.name).join(", ")));
    } else {
      left.appendChild(el("div", "who", t("lInstr")));
      left.appendChild(el("div", "say mono", r.case.instruction_id_list.map((x, i) => `${r.each && r.each[i] ? "✓" : "✕"} ${x}`).join("\n")));
    }
    if (r.think) right.appendChild(step("think", t("lThink"), r.think));
    right.appendChild(step(kindOf(set) === "bfcl" && r.calls && r.calls.length ? "call" : "answer", t("lAnswer"), r.answer || "—"));
  }
  d.appendChild(left);
  d.appendChild(right);
  return d;
}

function drawRow(set, r) {
  const row = el("div", "row");
  const head = el("button", "row-head");
  head.setAttribute("aria-expanded", "false");
  const statusCell = el("span");
  statusCell.appendChild(r.ok ? el("span", "badge ok", "✓ " + t("pass")) : el("span", "badge miss", "✕ " + t("miss")));
  head.appendChild(statusCell);
  head.appendChild(el("span", "q", caseText(set, r.case).replace(/\s+/g, " ")));
  head.appendChild(el("span", "a", (r.answer || "").replace(/\s+/g, " ")));
  const src = el("span", "src");
  const tag = kindOf(set) === "agent" ? r.case.cat : kindOf(set) === "bfcl" ? r.case.subset : (r.case.instruction_id_list[0] || "").split(":")[1];
  src.appendChild(el("span", "chip rec", tag || ""));
  head.appendChild(src);
  head.appendChild(el("span", "t", fmtMs(r.ms)));
  row.appendChild(head);
  head.onclick = () => {
    const open = row.querySelector(".detail");
    if (open) { open.remove(); head.setAttribute("aria-expanded", "false"); return; }
    head.setAttribute("aria-expanded", "true");
    row.appendChild(detailOf(set, r));
  };
  return row;
}

function drawResults() {
  const id = state.selected;
  const set = state.sets.find((s) => s.id === id);
  const results = (id && state.results[id]) || [];
  $("resultsHead").hidden = !results.length;
  $("results").replaceChildren();
  if (!results.length) return;
  $("resultsTitle").textContent = `${t("results")}: ${T[lang].sets[set.id][0]}`;
  document.querySelectorAll("[data-filter]").forEach((b) => b.classList.toggle("on", b.dataset.filter === state.filter));
  const rows = el("div", "rows");
  for (const r of results) {
    if (state.filter === "missed" && r.ok) continue;
    rows.appendChild(drawRow(set, r));
  }
  if (!rows.childNodes.length) {
    $("results").appendChild(el("div", "empty", "✓"));
    return;
  }
  $("results").appendChild(rows);
}

function draw() {
  drawSets();
  drawStats();
  drawResults();
}

async function runSets(sets) {
  if (state.running) return;
  state.running = true;
  showProbe();
  state.stopAsked = false;
  $("runAll").disabled = true;
  $("stop").hidden = false;
  $("progress").hidden = false;
  const total = sets.reduce((a, s) => a + s.cases.length, 0);
  let done = 0;
  try {
    for (const s of sets) {
      state.results[s.id] = [];
      state.selected = s.id;
      draw();
      for (const c of s.cases) {
        if (state.stopAsked) return;
        state.results[s.id].push(await runCase(s, c));
        done++;
        $("progressBar").style.width = `${(100 * done) / total}%`;
        $("progressText").textContent = `${done} / ${total}`;
        draw();
      }
    }
  } catch (e) {
    $("progressText").textContent = `${t("failed")}: ${e.message}`;
  } finally {
    state.running = false;
    showProbe();
    $("runAll").disabled = false;
    $("stop").hidden = true;
    draw();
  }
}

function downloadResults() {
  const dump = {
    model: "infosave/Embryo-340M-cmf",
    when: new Date().toISOString(),
    sets: state.sets.map((s) => ({
      id: s.id,
      results: (state.results[s.id] || []).map((r) => ({
        id: r.case.id, ok: r.ok, answer: r.answer, think: r.think || null, steps: r.steps || null,
        tokens: r.tokens, seconds: r.seconds, ms: Math.round(r.ms),
      })),
    })),
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(dump, null, 1)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "embryo-340m-alpha-results.json";
  a.click();
  URL.revokeObjectURL(url);
}

// ---- chat

const dialog = [];

function drawEmptyLog() {
  if (!dialog.length) $("log").replaceChildren(el("div", "empty", t("chatEmpty")));
}

// The model writes "<think> … </think>" before the answer: show the reasoning apart, in grey.
function splitThink(text) {
  const s = text.replace(/^\s+/, "");
  if (!s.startsWith("<think>")) return ["", text];
  const end = s.indexOf("</think>");
  if (end < 0) return [s.slice(7).trim(), ""];
  return [s.slice(7, end).trim(), s.slice(end + 8).trim()];
}

function paint(box, text) {
  const [think, answer] = splitThink(text);
  box.replaceChildren();
  if (think) box.appendChild(el("div", "reasoning", think));
  box.appendChild(el("span", "", answer || (think ? "…" : text)));
}

async function sendChat(text) {
  if (!text.trim()) return;
  if (!dialog.length) $("log").replaceChildren();
  dialog.push({ role: "user", content: text.trim() });
  $("log").appendChild(el("div", "msg user", text.trim()));
  const box = el("div", "msg bot");
  const body = el("div", "", "…");
  box.appendChild(body);
  $("log").appendChild(box);
  $("send").disabled = true;
  box.scrollIntoView({ block: "nearest" });
  const t0 = performance.now();
  try {
    const res = await fetch("api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: dialog.slice(-12), stream: true, max_tokens: 320 }),
    });
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      throw new Error(d.error || t("failed"));
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "", text2 = "", tokens = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") continue;
        const j = JSON.parse(payload);
        if (j.usage) tokens = j.usage.completion_tokens || tokens;
        const delta = j.choices && j.choices[0] && j.choices[0].delta && j.choices[0].delta.content;
        if (delta) {
          text2 += delta;
          tokens = Math.max(tokens, 0);
          paint(body, text2);
        }
      }
    }
    const answer = splitThink(text2)[1] || text2;
    dialog.push({ role: "assistant", content: answer || "…" });
    const ms = performance.now() - t0;
    const meta = el("div", "meta");
    meta.appendChild(el("span", "", tokens > 1 ? `${fmtMs(ms)} · ${Math.round((tokens * 1000) / ms)} tok/s` : fmtMs(ms)));
    box.appendChild(meta);
  } catch (e) {
    dialog.pop();
    body.textContent = `${t("failed")}: ${e.message}`;
  } finally {
    $("send").disabled = false;
    box.scrollIntoView({ block: "nearest" });
  }
}

// ---- static parts

function fillTable(id, rows, numFrom) {
  const tb = $(id);
  tb.replaceChildren();
  for (const row of rows) {
    const tr = el("tr");
    row.forEach((v, i) => tr.appendChild(el("td", i >= numFrom ? "num" : (i === 0 && id === "speed" ? "mono" : ""), v)));
    tb.appendChild(tr);
  }
}

function applyLang() {
  document.documentElement.lang = lang;
  const section = {en: "", ru: "#русский", zh: "#中文"}[lang];
  document.querySelector('[data-t="linkModel"]').href = "https://huggingface.co/infosave/Embryo-340M-cmf" + section;
  document.querySelectorAll("[data-t]").forEach((e) => { e.textContent = t(e.dataset.t); });
  document.querySelectorAll("[data-t-placeholder]").forEach((e) => { e.placeholder = t(e.dataset.tPlaceholder); });
  document.querySelectorAll("[data-lang]").forEach((b) => b.classList.toggle("on", b.dataset.lang === lang));
  for (const [img, name, cap] of [["figMemory", "memory", "capMemory"], ["figTools", "tools", "capTools"], ["figArch", "architecture", "capArch"], ["figQuality", "quality", "mQuality"]]) {
    $(img).src = `${ASSETS}${name}_${lang}.png`;
    $(img).alt = t(cap);
  }
  const demo = `${DEMO}${lang}.gif`;
  if ($("figDemo").src !== demo) $("figDemo").src = demo;
  $("figDemo").alt = t("capDemo");
  const feats = $("feats");
  feats.replaceChildren();
  for (const [a, b] of t("feats")) {
    const d = el("div", "feat");
    d.appendChild(el("b", "", a));
    d.appendChild(el("span", "", b));
    feats.appendChild(d);
  }
  const ex = $("examples");
  ex.replaceChildren();
  for (const q of t("examples")) {
    const b = el("button", "", q);
    b.type = "button";
    b.onclick = () => sendChat(q);
    ex.appendChild(b);
  }
  updateLab();
  fillTable("speed", FILES, 1);
  fillTable("quality", QUALITY, 1);
  fillTable("vs", t("vs"), 1);
  fillTable("patents", t("patents"), 9);
  drawEmptyLog();
  draw();
}

function selectTab(name) {
  document.querySelectorAll("[data-tab]").forEach((b) => {
    const on = b.dataset.tab === name;
    b.classList.toggle("on", on);
    b.setAttribute("aria-selected", on);
    b.setAttribute("aria-controls", b.dataset.tab);
    b.tabIndex = on ? 0 : -1;
    $(b.dataset.tab).hidden = !on;
  });
}

async function pollHealth() {
  try {
    const h = await (await fetch("api/health")).json();
    $("loading").hidden = h.ready;
    state.ready = h.ready;
    showProbe();
    $("runAll").disabled = !h.ready || state.running;
    $("send").disabled = !h.ready;
    drawSets();
    if (h.ready) return;
  } catch (e) {
    $("loading").hidden = false;
  }
  setTimeout(pollHealth, 1500);
}

async function init() {
  lang = detectLang();
  document.querySelectorAll("[data-lang]").forEach((b) => {
    b.onclick = () => {
      lang = b.dataset.lang;
      const url = new URL(location.href);
      url.searchParams.set("lang", lang);
      history.replaceState(null, "", url);
      try { localStorage.setItem("embryo340-lang", lang); } catch (e) { /* the choice lives for this page only */ }
      applyLang();
    };
  });
  document.querySelectorAll("[data-filter]").forEach((b) => { b.onclick = () => { state.filter = b.dataset.filter; drawResults(); }; });
  $("runAll").onclick = () => runSets(state.sets);
  $("stop").onclick = () => { state.stopAsked = true; };
  $("download").onclick = downloadResults;
  $("form").onsubmit = (e) => {
    e.preventDefault();
    const v = $("input").value;
    $("input").value = "";
    sendChat(v);
  };
  $("input").onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("form").requestSubmit();
    }
  };
  $("reset").onclick = () => { dialog.length = 0; $("log").replaceChildren(); drawEmptyLog(); };
  try {
    state.sets = (await (await fetch("tests.json")).json()).sets;
  } catch (e) {
    state.sets = [];
  }
  initLab();
  applyLang();
  pollHealth();
}

init();
