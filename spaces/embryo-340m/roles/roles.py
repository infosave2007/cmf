"""R96 field head: score packed Q12 features, without a text encoder or tools."""

import hashlib
import json
import struct
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = {
    "unit17-0.fcd": (30293, "b8c14526be98cfc6d9ea277940a05f423f03e026477fcedc32a3aa326ef9a05c"),
    "unit18-0.fcd": (30293, "72da41a6181f1d77f58f85d2e8f2ac4f461c6cb23d4ccebfbf5cbe7c888ecfdf"),
    "features.q12": (138240, "d30a1705380d016e5ad0da21ffd11f2e1a2047c41fc447cd9777c4cbf33f9811"),
    "examples.json": (28067, "a59ec3a87555d6dec62796fde027748ab62369d754d0a36402cefc767dd46c66"),
}
N = 864
ROW = struct.Struct("<864h")
F32 = struct.Struct("<f")
CLASSES = ("a", "b", "mul", "other")


def _read(name):
    size, expected = FILES[name]
    with (ROOT / name).open("rb") as src:
        data = src.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Missing or modified release file: " + name)
    return data


def _f32(value):
    return F32.unpack(F32.pack(value))[0]


def _dot(left, right):
    # Round each multiply and addition like the scalar Rust reference.
    total = 0.0
    for a, b in zip(left, right):
        total = _f32(total + _f32(a * b))
    return total


@lru_cache(maxsize=2)
def _weights(data):
    """Materialize the four quantity rows of U @ (S contracted with t) @ V."""
    length, = struct.unpack_from("<Q", data)
    h = json.loads(data[8:8 + length])
    if (h["format"] != "cmf-embryo-fcd-v1" or (h["r"], h["k"], h["tasks"]) != (8, 8, 1)
            or h["targets"] != [{"name": "hermes.phi7.unit92", "off": 0, "rows": 10, "cols": N}]):
        raise ValueError("Unexpected FCD target or shape")
    values = struct.unpack("<7512f", data[8 + length:])
    u, v, s, task = values[:80], values[80:6992], values[6992:7504], values[7504:]
    m = tuple(_dot(s[i:i + 8], task) for i in range(0, len(s), 8))
    weights = []
    for i in range(6, 10):  # Rows 0–5 are not used for quantity selection.
        proj = tuple(_dot(u[i * 8:i * 8 + 8], m[b::8]) for b in range(8))
        weights.append(tuple(_dot(proj, v[c::N]) for c in range(N)))
    return tuple(weights)


def _choose(values):
    best = max(values)
    return CLASSES[values.index(best)] if values.count(best) == 1 else None


def score(packet):
    """Classify one 1,728-byte input. No answer labels or prompts are accepted."""
    if not isinstance(packet, bytes) or len(packet) != ROW.size:
        raise ValueError("Expected one packed 864 × int16 row")
    q = ROW.unpack(packet)
    if q[0] != 4096 or any(abs(x) > 20480 for x in q):
        raise ValueError("Invalid bias or out-of-range feature")
    x = tuple(a / 4096.0 for a in q)
    scores = []
    for filename in ("unit17-0.fcd", "unit18-0.fcd"):
        scores.append([_dot(row, x) for row in _weights(_read(filename))])
    joint = [a + b for a, b in zip(*scores)]
    return {"predicted": _choose(joint), "seeds": [_choose(row) for row in scores]}


def load_demo():
    """Re-score all fixed features, then attach the matching display labels."""
    data = _read("features.q12")
    outputs = [score(data[i:i + ROW.size]) for i in range(0, len(data), ROW.size)]
    examples = json.loads(_read("examples.json"))
    if len(outputs) != len(examples):
        raise ValueError("Misaligned fixtures")
    return [dict(row, **result) for row, result in zip(examples, outputs)]


if __name__ == "__main__":
    rows = load_demo()
    print("Quantity selection with the topic given (not end-to-end tool use):")
    print(f"{sum(r['predicted'] == r['expected'] for r in rows)}/{len(rows)} correct")
    print(f"{sum(r['seeds'][0] == r['seeds'][1] for r in rows)}/{len(rows)} seed agreement")
