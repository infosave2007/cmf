#!/usr/bin/env python3
"""The rows a Dory 2.0 turbo file keeps exact: features from the engine over prompts with a planted fact, and the fit.

dory2_rows.py prompts TOKENIZER_JSON TEXT OUT_JSON [N] [CHARS]     (needs `tokenizers`)
dory2_rows.py fit CORTIQ MODEL PROMPTS_JSON OUT_WEIGHTS            (needs `numpy`)

OUT_WEIGHTS goes to `cortiq dory-turbo --exact-weights`. The far field seals after 2048 rows here, so that a prompt of
20000 characters has one."""
import json, os, random, subprocess, sys, tempfile

KINDS = [
    lambda k: (f"Remember this pass key: {k}. It is important.", k),
    lambda k: (f"Note: the access code for the archive is {k}.", k),
    lambda k: (f"The password of the staging server is qX{k}vT.", k),
    lambda k: (f"The meeting with Ilmari Voskresky was moved to room {k}.", k),
    lambda k: (f"Deploy with the token sk-{k}a{k[::-1]} and nothing else.", k),
]


def prompts(tokj, wiki, out, n=20, chars=20000):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokj)
    text = open(wiki, encoding="utf-8").read().replace("\r", "")
    random.seed(31)
    rows = []
    for s in range(n):
        key = "".join(random.choice("0123456789") for _ in range(6))
        at = random.randrange(0, len(text) - chars - 1)
        fill = text[at : at + chars]
        note, fact = KINDS[s % len(KINDS)](key)
        cut = random.randrange(chars // 10, chars // 2)
        q = "What was noted above? Reply briefly."
        msg = f"<|im_start|>user\n{fill[:cut]}\n\n{note}\n\n{fill[cut:]}\n\n{q}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        enc = tok.encode(msg, add_special_tokens=False)
        i0 = msg.find(fact, len(fill[:cut]))
        hit = [j for j, (a, b) in enumerate(enc.offsets) if a < i0 + len(fact) and b > i0]
        rows.append({"kind": s % len(KINDS), "text": msg, "tokens": len(enc.ids), "fact": hit})
        print(s, "tokens", len(enc.ids), "fact at", hit[:1], len(hit))
    json.dump(rows, open(out, "w"))


def fit(cortiq, model, src, out):
    import numpy as np

    f = tempfile.mktemp(suffix=".bin")
    os.environ.setdefault("CMF_GPU", "cuda")
    env = dict(os.environ, CMF_DORY_KV="last_loop", CMF_DORY_O1="32,1536,4,2048", CMF_DORY_EXACT="none:0", CMF_DORY_EXACT_FEATURES=f, CMF_MAX_SEQ="70000")
    Xs, Ys, Ks = [], [], []
    for s, p in enumerate(json.load(open(src))):
        if os.path.exists(f):
            os.remove(f)
        r = subprocess.run([cortiq, "run", model, "--raw", "-p", p["text"], "--greedy", "-n", "1"], capture_output=True, text=True, env=env, timeout=600)
        if not os.path.exists(f):
            print("no features", s, r.stderr[-400:], flush=True)
            continue
        F = np.fromfile(f, dtype=np.float32)
        nf = 96  # six attention layers, eight KV heads, two features
        rows = len(F) // nf
        X = F.reshape(rows, nf)
        # the engine may put a token of its own in front, and scores the rows before a prompt's last ones
        y = np.zeros(rows, dtype=bool)
        y[[j for j in p["fact"] if j < rows]] = True
        Xs.append(X), Ys.append(y), Ks.append(p["kind"])
        print(s, "kind", p["kind"], "tokens", p["tokens"], "scored", rows, "fact", p["fact"][:1], int(y.sum()), flush=True)

    def score(sv, y):
        r = np.argsort(np.argsort(-sv)) / len(sv) * 100
        return r[y].min(), r[y].mean(), r[y].max()

    def solve(train):
        pos = np.concatenate([Xs[i][Ys[i]] for i in train])
        neg = np.concatenate([Xs[i][~Ys[i]][::7] for i in train])
        return np.linalg.solve(np.cov(neg.T) + 1e-2 * np.eye(pos.shape[1]), pos.mean(0) - neg.mean(0))

    m = len(Xs)
    loo = np.array([score(Xs[i] @ solve([j for j in range(m) if j != i]), Ys[i]) for i in range(m)])
    print(f"leave one prompt out, place in %: best {loo[:,0].mean():.2f} mean {loo[:,1].mean():.2f} worst {loo[:,2].mean():.2f}")
    for k in sorted(set(Ks)):
        w = solve([i for i in range(m) if Ks[i] != k])
        a = np.array([score(Xs[i] @ w, Ys[i]) for i in range(m) if Ks[i] == k]).mean(0)
        print(f"  kind {k} left out: best {a[0]:.2f} mean {a[1]:.2f} worst {a[2]:.2f}")
    w = solve(list(range(m)))
    np.concatenate([[float(len(w))], w]).astype(np.float32).tofile(out)
    print("weights", len(w), "written to", out)


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "prompts":
        prompts(a[0], a[1], a[2], *map(int, a[3:]))
    else:
        fit(*a)
