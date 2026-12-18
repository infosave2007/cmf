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

## Формат / Contract / 格式

- CSV: `id`, `a` (group count), `b` (per group), any order. Use the two
  configured header names. `mul = a × b`. IDs, column names and scopes:
  ASCII letter followed by up to 63 letters, digits, underscores or hyphens;
  unique row IDs, no `total`. No quoting, 1–1024 rows, at most 128 KiB,
  integer values from 0 to 1,000,000. Maximum 128 methods.
- `sum|min|max|argmin|argmax` × `a|b|mul`. Tied extrema return all matching
  IDs in row order for `argmin` and `argmax`. Only the built-in table tool.
- Base layer 7 → word packets → R61 margins → R95 operation + R96 quantity.
  Both seeds must agree on both axes. Topic search compares centered,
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
  `contrast17.fcd`, `contrast18.fcd`. Their digests are pinned in the engine.
  This is not a claim that the additional assets are included in the public ONE.
