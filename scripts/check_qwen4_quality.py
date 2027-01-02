#!/usr/bin/env python3
"""Small greedy exact-answer check, not a general quality benchmark.

Run beside bench_qwen4_stream.py:
python3 check_qwen4_quality.py --url http://127.0.0.1:18201 --output answers.jsonl
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from bench_qwen4_stream import request, stream


def cases():
    yield "arithmetic", "Compute 37 * 48 - 126. Reply with digits only.", str(37 * 48 - 126)
    yield "time_ru", (
        "В одном часовом поясе поезд выехал в 23:48 и был в пути 2 часа 37 минут. "
        "Когда он прибыл? Ответ только в формате ЧЧ:ММ."
    ), "02:25"
    yield "format", (
        "Sort the following numbers in descending numerical order. Keep duplicates. "
        "Use commas without spaces, no other text: 17, 4, 17, 101, 32, 0."
    ), "101,32,17,17,4,0"
    yield "filter_ru", (
        "Из списка «роза, липа, клён, лиса, мак, лес» выбери слова на букву л. "
        "Сохрани порядок, напиши через точку с запятой без пробелов, без пояснений."
    ), "липа;лиса;лес"
    yield "logic", (
        "Liam finished before Ava. Noah finished after Ava but before Maya. "
        "These four runners finished without ties. Who was third? Reply with one name."
    ), "Noah"
    yield "count_ru", (
        "На складе было 18 коробок по 24 чашки. Продали треть всех чашек, "
        "затем ещё 47 чашек. Сколько чашек осталось? Напиши только число."
    ), str(18 * 24 * 2 // 3 - 47)
    yield "python", (
        "What does this Python 3 code print? Reply only with the printed value.\n"
        "xs = [1, 2, 3, 4, 5, 6, 7]\nprint(sum(x*x for x in xs[::-2] if x != 3))"
    ), "75"
    yield "scope", (
        "Give only the final printed string of this Python 3 snippet, with no quotes.\n"
        "a = ['r', 's']\nb = a\na += ['t']\na = a[::-1]\nb[0] = 'x'\nprint(''.join(b + a))"
    ), "xsttsr"
    yield "json_ru", (
        "Из строки «Заявка 408: Казань, 3 места, не оплачено» верни только JSON-объект "
        "с четырьмя полями: id (целое), city (строка), seats (целое), paid (логическое)."
    ), {"id": 408, "city": "Казань", "seats": 3, "paid": False}
    yield "aggregate", (
        "Rows (region, units): (W,4), (E,9), (W,6), (E,2), (W,3). "
        "Sum units by region. Return just a JSON object with integer fields W and E."
    ), {"W": 13, "E": 11}
    yield "extract", (
        "Ledger: X-35 old 17; X-53 new 91; X-35 new 62; X-53 old 43. "
        "What is the new value for X-35? Reply with digits only."
    ), "62"
    yield "logic_ru", (
        "Каждый красный жетон круглый. Некоторые круглые жетоны синие. "
        "Обязательно ли каждый круглый жетон красный? Учитывай только данные условия. "
        "Ответь одним словом: да или нет, строчными буквами без знаков препинания."
    ), "нет"
    yield "translation", (
        "Translate the Russian weekday «четверг» into English. "
        "Return only the weekday, capitalized."
    ), "Thursday"
    yield "missing", (
        "Inventory: bin 2 contains sand, bin 4 contains coal, bin 10 is empty. "
        "Return the contents of bin 6. If the bin is not listed, return the literal "
        "string NOT_LISTED. No other text."
    ), "NOT_LISTED"

    # Two different long prefixes, one direct lookup and one two-record query.
    tags = [f"{(i * 347 + 5871) % 10000:04d}" for i in range(112)]
    table = "\n".join(f"Station {i:03d} / tag {tag}" for i, tag in enumerate(tags))
    yield "long_lookup", (
        f"Station register, one entry per line:\n{table}\n"
        "Return only the four-digit tag for station 042."
    ), tags[42]
    labels = [f"R{(i * 71 + 125) % 997:03d}" for i in range(112)]
    rows = "\n".join(f"Рейс {i:03d}, сектор {label}" for i, label in enumerate(labels))
    yield "long_pair_ru", (
        f"Ведомость рейсов и секторов:\n{rows}\n"
        "Напиши коды секторов для рейсов 093 и 016 именно в этом порядке. "
        "Только два кода через запятую без пробелов."
    ), labels[93] + "," + labels[16]


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return result


def correct(text, expected):
    if isinstance(expected, str):
        return text.strip() == expected
    try:
        answer = json.loads(text, object_pairs_hook=unique_fields)
    except ValueError:
        return False
    # JSON object key order is immaterial, but 0 must not pass as false.
    return (answer == expected and
            all(type(answer[k]) is type(v) for k, v in expected.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=urlsplit, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (not args.url.hostname or args.url.scheme not in ("http", "https")
            or args.url.query or args.url.fragment):
        parser.error("--url must be an HTTP(S) base URL, without /v1")
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    with request(args.url, "/v1/models") as response:
        model = json.load(response)["data"][0]["id"]
    passed = total = 0
    with args.output.open("x", encoding="utf-8") as out:
        for name, prompt, expected in cases():
            row = stream(args.url, model, prompt, 64)
            ok = row["finish"] == "stop" and correct(row["text"], expected)
            row.update(case=name, expected=expected, correct=ok)
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            total += 1
            passed += int(ok)
            print(f"{name}: {'OK' if ok else 'FAIL'} ({row['prompt_tokens']} in)", flush=True)
    print(f"{model} exact answers: {passed}/{total}")


if __name__ == "__main__":
    main()
