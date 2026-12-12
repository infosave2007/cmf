#!/usr/bin/env python3
"""The fit that ranks rows for the shared slots of a file's fixed memory on the CPU
(`cortiq far-turbo --cpu-weights`): row features as the engine sees them while the text goes by,
over prompts with a planted fact, and a linear discriminant over them.

host_feat.py CORTIQ MODEL TOKENIZER_JSON WIKI OUT_WEIGHTS [PROMPTS] [CHARS] [WINDOW]

The text of the fit must not be the text the facts are checked on."""
import os, random, subprocess, sys, tempfile
import numpy as np
from tokenizers import Tokenizer

cortiq, model, tokj, wiki, out = sys.argv[1:6]
tok = Tokenizer.from_file(tokj)
prompts = int(sys.argv[6]) if len(sys.argv) > 6 else 60
chars = int(sys.argv[7]) if len(sys.argv) > 7 else 9000
window = int(sys.argv[8]) if len(sys.argv) > 8 else 512
text = open(wiki, encoding="utf-8").read().replace("\r", "")
rnd = random.Random(31)
WORDS = "amber birch canyon delta ember falcon granite harbor indigo juniper kestrel lagoon maple nectar onyx prairie".split()
NAMES = ["Ilse Vandermeer", "Tomas Okonkwo", "Priya Raghunathan", "Anselm Brightwater", "Keiko Lindqvist", "Mateus Ferreira"]
KINDS = [
    lambda k, w, p: (f"Remember this pass key: {k}. It is important.", k),
    lambda k, w, p: (f"Note: the access code for the {w} is {k}.", k),
    lambda k, w, p: (f"The password of the {w} server is qX{k}vT.", f"qX{k}vT"),
    lambda k, w, p: (f"The meeting with {p} was moved to room {k}.", k),
    lambda k, w, p: (f"Deploy with the token sk-{k}a{k[::-1]} and nothing else.", f"{k}a{k[::-1]}"),
    lambda k, w, p: (f"My name is {p} and I work at {w.title()} Systems.", p),
    lambda k, w, p: (f"Call {p} at +1 555 {k[:3]} {k[2:]} before noon.", f"555 {k[:3]} {k[2:]}"),
    lambda k, w, p: (f"The secret word is {w}{k[:2]}, do not forget it.", f"{w}{k[:2]}"),
]


Xs, Ys, Ks = [], [], []
feat = os.path.join(tempfile.mkdtemp(), "f.bin")
env = dict(os.environ, CMF_GPU="0", CMF_O1_HOST=f"{window},4,1,0", CMF_O1_HOST_FEATURES=feat, CMF_O1_TOKENS_DUMP=feat + ".ids")
for s in range(prompts):
    k = "".join(rnd.choice("0123456789") for _ in range(6))
    at = rnd.randrange(0, len(text) - chars - 1)
    fill = text[at:at + chars]
    note, fact = KINDS[s % len(KINDS)](k, rnd.choice(WORDS), rnd.choice(NAMES))
    cut = rnd.randrange(chars // 20, chars // 2)
    msg = f"{fill[:cut]}\n\n{note}\n\n{fill[cut:]}"
    for f in (feat, feat + ".ids"):
        if os.path.exists(f):
            os.remove(f)
    subprocess.run([cortiq, "run", model, "--prompt", msg, "--greedy", "--max-tokens", "1"], capture_output=True, env=env, timeout=1200)
    ids = np.fromfile(feat + ".ids", dtype=np.uint32)
    pieces = [tok.decode([int(t)], skip_special_tokens=False) for t in ids]
    ends = np.cumsum([len(p) for p in pieces])
    i0 = "".join(pieces).find(fact)
    if i0 < 0:
        print("fact not found", s, flush=True)
        continue
    rows = [j for j in range(len(ids)) if ends[j] - len(pieces[j]) < i0 + len(fact) and ends[j] > i0]
    raw = np.fromfile(feat, dtype=np.float32)
    # Positions ascend by one, so the record's width is where the second one starts.
    nf = next(n for n in range(2, 1 << 14) if len(raw) % n == 0 and np.array_equal(raw[::n][:64], raw[0] + np.arange(min(64, len(raw) // n))))
    F = raw.reshape(-1, nf)
    y = np.isin(F[:, 0].astype(int), rows)
    if not y.any():
        print("the fact never left the window", s, flush=True)
        continue
    Xs.append(F[:, 1:])
    Ys.append(y)
    Ks.append(s % len(KINDS))
    print(s, "kind", s % len(KINDS), "prompt", len(ids), "ranked", len(F), "fact rows", int(y.sum()), flush=True)


def fit(train):
    pos = np.concatenate([Xs[i][Ys[i]] for i in train])
    neg = np.concatenate([Xs[i][~Ys[i]][::3] for i in train])
    return np.linalg.solve(np.cov(neg.T) + 1e-2 * np.eye(pos.shape[1]), pos.mean(0) - neg.mean(0))


def place(sv, y):
    r = np.argsort(np.argsort(-sv))
    return r[y].max(), len(sv)


for k in sorted(set(Ks)):
    w = fit([i for i in range(len(Xs)) if Ks[i] != k])
    worst = [place(Xs[i] @ w, Ys[i]) for i in range(len(Xs)) if Ks[i] == k]
    print(f"kind {k} left out: the fact's last row is number", " ".join(str(a) for a, _ in worst), f"of {worst[0][1]}")
w = fit(list(range(len(Xs))))
np.concatenate([[len(w)], w]).astype(np.float32).tofile(out)
print("weights", Xs[0].shape[1], "written to", out)
