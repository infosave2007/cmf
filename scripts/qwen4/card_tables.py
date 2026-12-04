#!/usr/bin/env python3
"""The speed tables of the Qwen4-35B-A3B CMF page (docs/hf/Qwen4-35B-A3B-cmf.md), in English, Russian and Chinese,
from the same rows as its figures (st_rows.py): card_tables.py FILES.json CARDS.json CARD.md (rewritten in place).

Each table is found by its header line and keeps it; only the rows under the separator are replaced:
- the files tables (CUDA, then Vulkan, in each language): prompt tokens, first token q2tp / q4tp, decode q2tp / q4tp;
- the smaller-card tables (CUDA, then Vulkan): first token and decode at the three prompt lengths, card memory.
Russian rows take a decimal comma. The text around the tables is not touched."""
import json
import sys

files, cards, path = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
GB = {"en": "GB", "ru": "ГБ", "zh": "GB"}
FILE_HEAD = {"en": "| prompt, tokens | first token, s (`q2tp`)", "ru": "| промпт, токенов | первый токен, с (`q2tp`)",
             "zh": "| 提示词，token | 首个 token，秒（`q2tp`）"}
CARD_HEAD = {"en": "| card | first token, s (", "ru": "| карта | первый токен, с (", "zh": "| 显卡 | 首个 token，秒（"}


def num(lang, v, nd):
    s = f"{v:.{nd}f}"
    return s.replace(".", ",") if lang == "ru" else s


def tok(c):
    return f"{c:,}".replace(",", " ")


def first(lang, v):
    return num(lang, v, 2 if v < 10 else 1)


def files_rows(lang, d):
    q2 = {r["ctx"]: r for r in d["q2tp"]}
    q4 = {r["ctx"]: r for r in d.get("q4tp", [])}
    out = []
    for c in sorted(q2):
        # q4tp's prompt can be a token longer or shorter (the chat template): the nearest within 2 %
        r4 = q4.get(c) or next((q4[k] for k in sorted(q4, key=lambda k: abs(k - c)) if abs(k - c) <= 0.02 * c), None)
        a = q2[c]
        out.append(f"| {tok(c)} | {first(lang, a['ttft'])} | {first(lang, r4['ttft']) if r4 else '—'} | "
                   f"{num(lang, a['decode'], 1)} | {num(lang, r4['decode'], 1) if r4 else '—'} |")
    return out


def cards_rows(lang, d):
    out = []
    for k in ("12", "8", "6"):
        rows = sorted(d.get(k, []), key=lambda r: r["ctx"])
        if not rows:
            continue
        out.append(f"| {k} {GB[lang]} | {' / '.join(first(lang, r['ttft']) for r in rows)} | "
                   f"{' / '.join(num(lang, r['decode'], 1) for r in rows)} | {num(lang, max(r['vram_gb'] for r in rows), 1)} |")
    return out


lines = open(path, encoding="utf-8").read().split("\n")
n = 0
for lang in ("en", "ru", "zh"):
    for head, make, src in ((FILE_HEAD[lang], files_rows, files), (CARD_HEAD[lang], cards_rows, cards)):
        at = [i for i, l in enumerate(lines) if l.startswith(head)]
        assert len(at) == 2, (lang, head, at)
        # the CUDA table comes first, then the Vulkan one; the later one is rewritten first, so the earlier index holds
        for i, bk in reversed(list(zip(at, ("cuda", "vulkan")))):
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            lines[i + 2:j] = make(lang, src[bk])
            n += 1
open(path, "w", encoding="utf-8").write("\n".join(lines))
print(f"{n} tables")
