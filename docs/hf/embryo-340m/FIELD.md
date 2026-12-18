# ONE Field · RU / EN / 中文

**RU.** Экспериментальная функция CLI для таблиц, не обновление файлов на HF.
Нужен **один CMF с секцией field**. Обычный ONE без неё по-прежнему
работает, но новые операции отклоняются. Для сборки файла автору нужны
дополнительные обученные головы; это не файлы для запуска пользователя.
Не путайте выбор по активациям модели с поиском точной фразы.

**EN.** Experimental CLI for tables. This does not change the public HF
artifacts. Inference takes **one field-enabled CMF**. Legacy ONE files keep
their original behavior but reject field commands. Only authors need the
additional trained heads at pack time. Matching uses model activations,
not exact question aliases.

**中文。** 这是用于表格的实验性命令行功能，并未更新 HF 上的模型。
推理只需**一个含 field 的 CMF**。旧版 ONE 仍可使用原有功能，但会拒绝新命令。
只有打包时才需要额外的已训练分类头。匹配依据模型激活值，不依赖问题的精确文本。

## Пример / Walkthrough / 示例

```bash
cargo build --locked --release -p cortiq-cli
export PATH="$PWD/target/release:$PATH" CMF_GPU=0
M=field.cmf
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
Чтобы назвать тему явно, добавьте `--topic theatre`. Иначе модель ищет
среди тем проекта. Слабое совпадение, неоднозначность или отсутствие
метода приводят к отказу без перебора остальных карточек. Согласие моделей
не исключает ошибок. Это не свободный чат и не право исполнять команды.
Проекты разделяют поиск, не доступ к файлу. Отзыв меняет активный заголовок
новой копии, не стирает старые данные. Не вводите секреты в командную строку.

**EN.** Preview computes locally without writing. Check operation, column and
value; `learn` recomputes and checks all three. A method stores the bilingual
schema and action, not the result or CSV. Add `--topic theatre` to pin the
topic. Otherwise the engine searches this project's topics; weak matches,
ambiguity and missing methods stop without retrying a different card. Agreement
can be wrong. No free chat, shell or filesystem tools here. Project scoping is
not access control. Revocation changes the new active header, not old bytes.
Do not put secrets in command lines.

**中文。** 预览只在本地计算，不写入。请核对操作、列和值；`learn` 会重新计算并
核验三项。卡片保存双语结构和操作，不保存答案或 CSV。可用 `--topic theatre`
指定主题，否则只在该项目中检索。匹配不足、存在歧义或缺少已授权的方法时停止，
不会尝试其他卡片。一致判断也可能出错。此功能不提供自由对话、系统命令或文件访问。
项目范围不是访问权限。撤销仅改变新文件的活动头，不会擦除历史字节。勿在命令行输入机密。

## Лишние условия / Extra conditions / 附加条件

**RU.** Инструмент считает всю таблицу. Вопрос с условием («электрических
фургонов», «в первых двух магазинах») он выполнить не может, поэтому каждое
слово вопроса должно быть объяснено: схемой темы, словами подтверждённых
уроков этой темы или набором обычных слов вопроса, который сравнивается по
активациям слоя 7. Иначе ответ `unexplained_words` со списком таких слов.
Незнакомый пересказ тоже отклоняется. Чтобы тема приняла новое слово,
подтвердите урок с ним: предпросмотр показывает такие слова в `new_words`.

**EN.** The tool always computes over the whole table and cannot apply a
condition ("electric vans", "in the first two shops"). So every word of the
question must be explained by the topic's schema, by a confirmed lesson of that
topic, or by a bank of plain question words compared as layer 7 activations.
Otherwise the result is `unexplained_words` with those words listed. An unknown
paraphrase is refused too. To let a topic accept a word, confirm a lesson that
uses it: the preview lists such words in `new_words`.

**中文。** 该工具总是计算整张表，无法处理附加条件（如“电动货车”“前两家店”）。
因此问题中的每个词都必须能由主题结构、该主题已确认的课程用词，或普通问句词库
（按第 7 层激活值比较）来解释；否则返回 `unexplained_words` 并列出这些词。
陌生的改写同样会被拒绝。若要让主题接受某个词，请确认一条使用该词的课程；
预览会在 `new_words` 中显示这些词。

The bank is the optional asset `plain.bin`. Files without it keep working but
do not run this check; `memory install-field` adds it to such a file.

## Какая величина / Which quantity / 哪个量

**RU.** «Сколько рядов», «сколько мест в ряду» и «сколько мест всего» это три
разные величины. Их различает навык DTG-MA: мягкая маска на нейроны всех
16 слоёв, по одному числу от 0 до 1 на нейрон, 245 КБ. Веса модели не меняются
и не копируются. Маска накладывается на время одного вопроса, модель читает
названия из схемы и вопрос и отвечает одной буквой. Таблицу навык не видит.
Если он уверен не меньше чем на 95 %, величину выбирает он, иначе с ним должны
согласиться три прежних голоса. Операцию по-прежнему выбирают только они.
Когда навык видит, что вопрос о другом, ответ `more_than_the_table`.

**EN.** "How many rows", "how many seats per row" and "how many seats in all"
ask about three different quantities. The DTG-MA skill tells them apart: a soft
mask over the neurons of all 16 layers, one number between 0 and 1 per neuron,
245 KB. The weights are neither changed nor copied. The mask is on for one
question only; the model reads the schema's labels and the question and answers
with one letter. The skill never sees the table. At 95 % confidence or more it
picks the quantity; below that the three earlier votes must agree with it. The
operation is still picked by those votes alone. When the skill reads a question
about something else, the result is `more_than_the_table`.

**中文。** “多少排”“每排多少座”“总共多少座”是三个不同的量。DTG-MA 技能负责区分它们：
它是覆盖全部 16 层神经元的软掩码，每个神经元一个 0 到 1 之间的数，共 245 KB。
模型权重既不改变也不复制。掩码只在处理一个问题时生效；模型读取主题结构中的名称和
问题，用一个字母作答。该技能看不到表格。置信度达到 95 % 时由它决定量，否则原有的
三个投票必须与它一致。运算仍只由这三个投票决定。若技能判断问题问的是别的内容，
则返回 `more_than_the_table`。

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
  pinned in the engine.
  This is not a claim that the additional assets are included in the public ONE.
