# Table memory · RU / EN / 中文

**RU.** Покажите модели один вопрос к таблице и подтвердите ответ: действие
запишется в новую копию файла. После этого она отвечает на такие вопросы
по-русски и по-английски, с другими числами, строками и порядком колонок,
в новом процессе. Вопрос читает модель, считает движок. Всё лежит в **одном
файле CMF**; файлы без этой части работают как раньше, а новые команды
отклоняют. Поиск идёт по активациям модели, а не по точной фразе.

**EN.** Show the model one question about a table and confirm the answer: the
method is written into a new copy of the file. From then on it answers such
questions in English and Russian, with other numbers, rows and column order, in
a new process. The model reads the question, the engine does the arithmetic.
Everything is in **one CMF file**; files without this part keep their behavior
but reject the new commands. Matching uses model activations, not exact phrases.

**中文。** 给模型看一个关于表格的问题并确认答案，该方法就会写入文件的新副本。
此后它能用英语和俄语回答同类问题，数字、行和列顺序都可以不同，也可以在新进程中运行。
模型负责理解问题，引擎负责计算。一切都在**一个 CMF 文件**中；不含此部分的文件行为不变，
但会拒绝新命令。匹配依据模型激活值，而非精确短语。

## Готовые темы / Ready topics / 现成主题

The [alpha file](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf)
has a project `demo` with four topics (theatre, school, hotel, orchard). Each
of its methods was taught with one English question; no Russian question was used.

```bash
M=embryo-340m-alpha-tools-q8_2f.cmf
cortiq agent "$M" --project demo -p 'В какой школе больше всего учеников?' \
  --table $'id,classes,pupils_per_class\nNorth,24,22\nRiver,18,27\nHill,30,19'
```

**RU.** Через сервер достаточно вставить в сообщение вопрос и таблицу из Excel
или CSV: если её колонки знакомы проекту, ответит движок, а не свободная
генерация. Таблица нужна в каждом сообщении. **EN.** Over the server, paste the
question and the table (CSV or copied from a spreadsheet) into one message: if
the project knows its columns, the engine answers, not free generation. Every
question needs its table. **中文。** 通过服务器使用时，把问题和表格（CSV
或从电子表格复制）放在同一条消息中：若项目认识这些列，则由引擎作答，而非自由生成。每个问题都要附上表格。

```bash
CMF_FIELD_PROJECT=demo cortiq serve "$M" --host 127.0.0.1 --port 8000
```

**RU.** Так же отвечает сервер агенту, который прислал свои функции в `tools`:
таблицу знакомой темы он либо считает, либо отказывается отвечать. Чтобы такая
таблица попала в функцию клиента («сохрани эту таблицу»), передайте
`"tool_choice": "required"` или имя функции. **EN.** An agent that offers its own
functions in `tools` gets the same: a table of a taught topic is either computed
or declined. To pass such a table to a client function ("save this table"), send
`"tool_choice": "required"` or name the function. **中文。** 若智能体在 `tools`
中提供了自己的函数，行为相同：已学主题的表格要么被计算，要么被拒答。如需把这样的表格交给客户端函数
（“保存这张表”），请传入 `"tool_choice": "required"` 或指定函数名。

## Пример / Walkthrough / 示例

```bash
cargo install cortiq-cli --version 0.9.51
export CMF_GPU=0
schema='{"project":"stage","topic":"theatre","a":"rows","b":"capacity","en":{"entity":"theatre","a":"rows","b":"seats per row","mul":"seats"},"ru":{"entity":"театр","a":"ряды","b":"места в одном ряду","mul":"места"}}'
q='What is the largest number of seats per row among all the theatres?'
csv=$'id,rows,capacity\nBelle,21,4\nLuna,9,17\nVega,11,15'

# 1. Preview the local calculation, no write. Check op=max, column=b, answer=17.
cortiq agent "$M" --project stage --topic theatre --preview "$schema" -p "$q" --table "$csv"

# 2. Only after checking all three values. Always choose a NEW file.
cortiq memory learn "$M" --schema "$schema" -p "$q" --table "$csv" \
  --confirm max:b:17 --out learned.cmf

# 3. New process, language, columns, IDs and numbers. No schema or topic supplied.
fresh=$'capacity,id,rows\n18,Gamma,19\n7,Delta,29\n23,Epsilon,8'
cortiq agent learned.cmf --project stage --table "$fresh" \
  -p 'В театре сколько максимум мест в одном ряду?'

# 4. Revoke this method in another new copy.
cortiq memory revoke learned.cmf --project stage --topic theatre \
  --op max --role b --out revoked.cmf
cortiq memory list revoked.cmf
```

**RU.** Предпросмотр вычисляет результат, но ничего не записывает. Сверьте
операцию, колонку и число; команда `learn` повторит вычисление и проверит
совпадение. Карточка содержит двуязычную схему и метод, а не ответ и не CSV.
Чтобы назвать тему явно, добавьте `--topic theatre`. Иначе тему определяют
колонки таблицы, а если они подходят нескольким темам, модель выбирает среди них
по вопросу. Вопрос о другой теме отклоняется. Слабое совпадение, неоднозначность или отсутствие
метода приводят к отказу без перебора остальных карточек. Согласие моделей
не исключает ошибок. Это не свободный чат и не право исполнять команды.
Проекты разделяют поиск, не доступ к файлу. Отзыв убирает действие из новой
копии; в исходном файле оно остаётся. Не вводите секреты в командную строку.

**EN.** Preview computes locally without writing. Check operation, column and
value; `learn` recomputes and checks all three. A method stores the bilingual
schema and action, not the result or CSV. Add `--topic theatre` to pin the
topic. Otherwise the table's columns name it; if several topics share them, the
model picks one by the question. A question about another topic is refused; weak matches,
ambiguity and missing methods stop without retrying a different card. Agreement
can be wrong. No free chat, shell or filesystem tools here. Project scoping is
not access control. Revocation removes the method from the new copy; the file it
was made from still has it. Do not put secrets in command lines.

**中文。** 预览只在本地计算，不写入。请核对操作、列和值；`learn` 会重新计算并
核验三项。卡片保存双语结构和操作，不保存答案或 CSV。可用 `--topic theatre`
指定主题，否则由表格的列名确定主题；若多个主题列名相同，则由模型根据问题选择。
涉及其他主题的问题会被拒绝。匹配不足、存在歧义或缺少已授权的方法时停止，
不会尝试其他卡片。一致判断也可能出错。此功能不提供自由对话、系统命令或文件访问。
项目范围不是访问权限。撤销会从新副本中移除该方法，原文件中仍然保留。勿在命令行输入机密。

## Лишние условия / Extra conditions / 附加条件

**RU.** Инструмент считает всю таблицу. Вопрос с условием («электрических
фургонов», «в первых двух магазинах») он выполнить не может, поэтому каждое
слово вопроса должно быть объяснено: схемой темы, словами подтверждённых
уроков этой темы или набором слов-связок, который сравнивается по активациям
слоя 7. Набор собран из 1 800 живых вопросов на двух языках: в него попали
только слова, которые встречаются в трёх и более темах. Иначе ответ `unexplained_words` со списком таких слов.
Числа словами («второй», «двух») отклоняются, как и цифры. Чтобы тема приняла новое слово,
подтвердите урок с ним: предпросмотр показывает такие слова в `new_words`. Если
вопрос всё же удалось прочитать, отказ содержит `reading`: операцию и колонку,
которые можно показать человеку и подтвердить уроком. Если метод у темы уже есть,
такой урок добавит к нему новые слова, прежние останутся. Подтверждайте слово, только если
оно не сужает таблицу: после урока «старых лоз» тема посчитает все лозы, а не только старые. Вопрос, который сам был бы
отклонён, уроком не станет: предпросмотр, урок и ответ проходят одну проверку.

Колонки хранят только количества. Вопрос о свойстве («самые дешёвые номера»,
«какой сад старше») или о размере самих предметов («самые крупные яблоки»)
отклоняется так же, `unexplained_words`. Если вопрос не говорит, что считать
(«какая школа самая большая?»), ответ `unnamed_quantity` и список колонок в
`columns`. Урок с таким вопросом закрепит за темой ваше понимание этого слова.

**EN.** The tool always computes over the whole table and cannot apply a
condition ("electric vans", "in the first two shops"). So every word of the
question must be explained by the topic's schema, by a confirmed lesson of that
topic, or by a bank of connecting words compared as layer 7 activations. The
bank comes from 1,800 natural questions in both languages and holds only words
used in three or more topics. Otherwise the result is `unexplained_words` with those words listed. Numbers
written as words ("second", "two") are refused like digits. To let a topic accept a word, confirm a lesson that
uses it: the preview lists such words in `new_words`. If the question could be
read all the same, the refusal has `reading`, the operation and column to show
to the user and to confirm with a lesson. When the topic already has the method,
such a lesson adds its new words and the earlier ones stay. Confirm a word only if it
does not narrow the table: after a lesson with "old vines" the topic counts all vines, not only the old ones. A question that would
be refused cannot be taught: preview, lesson and answer share one check.

The columns hold counts only. A question about a property ("the cheapest
rooms", "which orchard is older") or about the size of the things themselves
("the largest apples") is refused the same way, as `unexplained_words`. A
question that does not say what to count ("which school is the largest?") gets
`unnamed_quantity` with the columns listed in `columns`. A lesson with such a
question settles what the word means for the topic.

**中文。** 该工具总是计算整张表，无法处理附加条件（如“电动货车”“前两家店”）。
因此问题中的每个词都必须能由主题结构、该主题已确认的课程用词，或连接词词库（按第 7 层激活值比较）来解释。
词库取自两种语言的 1,800 个自然问句，只收录出现在三个及以上主题中的词；否则返回 `unexplained_words` 并列出这些词。
用文字写出的数字（如“第二”“两家”）与阿拉伯数字一样会被拒绝。若要让主题接受某个词，请确认一条使用该词的课程；
预览会在 `new_words` 中显示这些词。如果问题仍可读懂，拒绝结果会包含 `reading`
（运算和列），可展示给用户并通过一条课程确认。若该主题已有此方法，这条课程会为它添加新词，
原有的词保持不变。只有当某个词不会缩小表格范围时才应确认：若用“老葡萄藤”授课，该主题之后会统计所有葡萄藤，而不只是老的。会被拒绝的问题无法作为课程：预览、课程和回答使用同一检查。

各列只保存数量。询问属性（如“最便宜的房间”“哪个果园更老”）或物品本身大小（如“最大的苹果”）的问题
同样以 `unexplained_words` 拒绝。没有说明要数什么的问题（如“哪所学校最大？”）返回 `unnamed_quantity`，
并在 `columns` 中列出各列。用这样的问题授课，就为该主题确定了这个词的含义。

**Предел / Limit / 限制.** Лучше всего читаются обычные формулировки. На 120
вопросах, которые независимый автор написал вольно, файл верно ответил на 26,
на остальные отказался отвечать, неверных вызовов не было. / Plain wording reads
best. Of 120 questions an independent author wrote in free wording, the file
answered 26 right and declined the rest, with no wrong call. / 常规问法效果最好。
对独立作者随意撰写的 120 个问题，文件答对 26 个，其余拒绝作答，没有错误调用。

The bank is the optional asset `plain.bin`. Files without it keep working but
do not run this check; `memory install-field` adds it to such a file.

## Какая величина / Which quantity / 哪个量

**RU.** «Сколько рядов», «сколько мест в ряду» и «сколько мест всего» это три
разные величины. Их различает навык DTG-MA: мягкая маска на нейроны всех
16 слоёв, по одному числу от 0 до 1 на нейрон, 245 КБ. Веса модели не меняются
и не копируются. Маска накладывается на время одного вопроса, модель читает
названия из схемы и вопрос и отвечает одной буквой. Таблицу навык не видит.
Если он уверен не меньше чем на 99 %, величину выбирает он, иначе с ним должны
согласиться три прежних голоса. Операцию по-прежнему выбирают только они.
Когда навык видит, что вопрос о другом, ответ `more_than_the_table`. Вопрос, который
навык не может прочитать целиком (примерно от 100 токенов), отклоняется: `question_too_long`.

**EN.** "How many rows", "how many seats per row" and "how many seats in all"
ask about three different quantities. The DTG-MA skill tells them apart: a soft
mask over the neurons of all 16 layers, one number between 0 and 1 per neuron,
245 KB. The weights are neither changed nor copied. The mask is on for one
question only; the model reads the schema's labels and the question and answers
with one letter. The skill never sees the table. At 99 % confidence or more it
picks the quantity; below that the three earlier votes must agree with it. The
operation is still picked by those votes alone. When the skill reads a question
about something else, the result is `more_than_the_table`. A question the skill
cannot read whole (from about 100 tokens) is refused: `question_too_long`.

**中文。** “多少排”“每排多少座”“总共多少座”是三个不同的量。DTG-MA 技能负责区分它们：
它是覆盖全部 16 层神经元的软掩码，每个神经元一个 0 到 1 之间的数，共 245 KB。
模型权重既不改变也不复制。掩码只在处理一个问题时生效；模型读取主题结构中的名称和
问题，用一个字母作答。该技能看不到表格。置信度达到 99 % 时由它决定量，否则原有的
三个投票必须与它一致。运算仍只由这三个投票决定。若技能判断问题问的是别的内容，
则返回 `more_than_the_table`。技能无法完整读取的问题（约 100 个 token 以上）会被拒绝：`question_too_long`。

The skill is the optional asset `role.dtg`. Without it the three votes pick the
quantity alone, as before; `memory install-field` adds it.

## Формат / Contract / 格式

- CSV: `id`, `a` (group count), `b` (per group), any order. Use the two
  configured header names. `mul = a × b`. IDs, column names and scopes:
  ASCII letter followed by up to 63 letters, digits, underscores or hyphens;
  unique row IDs, no `total`. No quoting, 1–1024 rows, at most 128 KiB,
  integer values from 0 to 1,000,000. Maximum 128 methods.
- `sum|min|max|argmin|argmax` × `a|b|mul`. Tied extrema return all matching
  IDs in row order for `argmin` and `argmax`. Only the built-in table tool.
- Base layer 7 → word packets → R61 margins → R95 operation + R96 quantity;
  the `role.dtg` mask, when present, reads the quantity from the whole model.
  Both seeds must agree on the operation, and on the quantity too when the mask
  is absent or unsure. Topic search compares centered,
  normalized word activations against the RU/EN fields of active methods.
  Its heuristic thresholds are not probabilities. Use only trusted CMFs.
- `cortiq selftest` verifies assets, fixed replay and original live probes.
  For the separate end-to-end test on an empty method book run
  `python3 scripts/field_acceptance.py "$(command -v cortiq)" "$M"`.
  It needs space for two temporary copies. For offline evaluation build
  `cargo build --locked --release -p cortiq-cli --example field_panel`.
  Feed JSONL `{schema,question}` to `field_panel MODEL` for both vote triples
  (joint, seed 17, seed 18); feed `{question,csv}` to `field_panel MODEL PROJECT`
  for inferred-topic, read-only recall. Neither mode accepts reference answers.
- Authoring only: `cortiq memory install-field ONE.cmf --data ASSETS --out field.cmf`
  requires `center.bin`, `contract17-0.fcd`, `contract18-0.fcd`,
  `contrast17.fcd`, `contrast18.fcd`, `plain.bin`, `role.dtg`. On a file that lacks
  only `plain.bin` or `role.dtg` it reads and adds just those. Their digests are
  pinned in the engine. The public alpha file already carries all seven.
