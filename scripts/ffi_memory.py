#!/usr/bin/env python3
"""The published file's memory through the C ABI, the way an app uses it.
   python3 scripts/ffi_memory.py libcortiq_ffi.{so,dylib} MODEL.cmf      (writes only into a temporary copy)"""
import ctypes as C, json, os, pathlib, resource, shutil, sys, tempfile, time

os.environ.setdefault("CMF_GPU", "0")
lib, source = C.CDLL(str(pathlib.Path(sys.argv[1]).resolve())), pathlib.Path(sys.argv[2]).resolve()
CB = C.CFUNCTYPE(C.c_bool, C.c_char_p, C.c_void_p)
for name, res, args in [("load", C.c_void_p, [C.c_char_p]), ("free", None, [C.c_void_p]), ("last_error", C.c_char_p, []),
                        ("last_route", C.c_char_p, [C.c_void_p]), ("memory", C.c_char_p, [C.c_void_p, C.c_char_p]),
                        ("chat_messages", C.c_int32, [C.c_void_p, C.c_char_p, C.c_uint32, CB, C.c_void_p])]:
    f = getattr(lib, "cortiq_" + name); f.restype, f.argtypes = res, args
took = {}


class Refused(Exception): pass


def timed(name, f):
    t = time.perf_counter(); r = f(); took.setdefault(name, []).append((time.perf_counter() - t) * 1e3); return r


def load(path):
    h = timed("load", lambda: lib.cortiq_load(str(path).encode())); assert h, lib.cortiq_last_error(); return h


def memory(h, **request):
    r = timed(request["do"], lambda: lib.cortiq_memory(h, json.dumps(request, ensure_ascii=False).encode()))
    if r is None: raise Refused(lib.cortiq_last_error().decode())
    return json.loads(r)


def refused(h, part, **request):
    try: memory(h, **request)
    except Refused as e: assert part in str(e), e; return
    raise AssertionError(f"accepted: {request}")


def chat(h, *turns, kind="chat"):
    out = []; messages = [{"role": ("user", "assistant")[i % 2], "content": t} for i, t in enumerate(turns)]
    n = timed(kind, lambda: lib.cortiq_chat_messages(h, json.dumps(messages, ensure_ascii=False).encode(), 48, CB(lambda s, _: out.append(s) or True), None))
    assert n >= 0, lib.cortiq_last_error()
    return n, b"".join(out).decode(), json.loads(lib.cortiq_last_route(h))


def table(h, question, csv): return chat(h, f"{question}\n\n{csv}", kind="table in chat")


SCHEMA = {"project": "home", "topic": "greenhouse", "a": "beds", "b": "plants",
          "en": {"entity": "greenhouse", "a": "beds", "b": "plants in one bed", "mul": "plants"},
          "ru": {"entity": "теплица", "a": "грядки", "b": "растения на одной грядке", "mul": "растения"}}
CSV = "id,beds,plants\nNorth,4,30\nSouth,7,12\nPond,5,21"
BEST, MOST = "Which greenhouse has the most plants in total?", "В какой теплице больше всего растений?"

with tempfile.TemporaryDirectory(prefix="ffi-memory-", dir=source.parent) as td:
    path = pathlib.Path(td, "model.cmf"); shutil.copy(source, path); path.chmod(0o600); size = path.stat().st_size
    h = load(path); info = memory(h, do="info")
    assert info["tables"] and info["project"] is None and "demo" in info["projects"] and info["cards"] and info["system"]
    for card in info["cards"]:
        n, text, route = chat(h, card["keys"][0]); assert (n, text, route["target"]) == (0, card["text"], "portable_card"), card
    print("cards answered word for word:", len(info["cards"]))

    # Without a project a pasted table is ordinary chat, as before.
    n, text, route = table(h, BEST, CSV); assert n > 0 and route.get("target") not in ("field_card", "field_blocked"), route
    # A project of one's own: nothing is taught yet, then one lesson.
    assert memory(h, do="project", name="home") == {"project": "home", "topics": 0}
    ask = dict(schema=SCHEMA, question=BEST, table=CSV)
    seen = memory(h, do="preview", **ask); assert seen["answer"] == "North" and seen["confirm"] == "argmax:mul:North", seen
    refused(h, "not confirmed", do="learn", confirm="argmax:mul:South", **ask)
    print("accepted words:", memory(h, do="learn", confirm=seen["confirm"], **ask)["words"])
    for q in (BEST, MOST):
        for csv, want in ((CSV, "North"), ("id,beds,plants\nAlpha,2,9\nBeta,3,8", "Beta"), ("plants\tid\tbeds\n10\tGlass\t9\n50\tStone\t2", "Stone")):
            n, text, route = table(h, q, csv)
            assert (n, text, route["target"]) == (0, want, "field_card") and route["table"]["answer"] == want, (q, text, route)
    # Refusals are sentences for the person and data for the app.
    n, text, route = table(h, "Which greenhouse has the most plants when it rains?", CSV)
    assert n == 0 and route["target"] == "field_blocked" and route["table"]["blocked"], (text, route); print("condition:", text)
    n, text, route = table(h, "Сколько всего растений?", CSV); assert route["target"] == "field_blocked", route; print("not taught:", text)
    n, text, route = table(h, BEST, "id,beds,plants\nNorth,4,30\nSouth,7"); assert route["target"] == "field_blocked", route; print("damaged row:", text)
    # The conversation goes on around it, and a table only counts in the newest message.
    n, text, route = chat(h, f"{BEST}\n\n{CSV}", "North", "Thank you! Say hello."); assert n > 0 and "field" not in str(route.get("target")), route

    # Kept in the file only after a save; another program's copy is never overwritten.
    other = load(path); assert "home" not in memory(other, do="info")["projects"]
    memory(h, do="remember", keys=["Когда полив?"], answer="Утром во вторник"); memory(h, do="save")
    refused(other, "changed since", do="save"); lib.cortiq_free(other)
    assert chat(h, "когда полив")[1] == "Утром во вторник" and table(h, MOST, CSV)[1] == "North" and chat(h, "Say hello.")[0] > 0
    lib.cortiq_free(h); h = load(path)
    assert table(h, BEST, CSV)[0] > 0, "a project is opened by the app, not by the file"
    assert memory(h, do="project", name="home")["topics"] == 1 and table(h, MOST, CSV)[1] == "North"
    topics = {m["schema"]["topic"] for m in info["methods"] if m["schema"]["project"] == "demo"}
    assert memory(h, do="project", name="demo")["topics"] == len(topics) > 1
    # Forgotten everywhere, and the file holds the published memory again.
    memory(h, do="project", name="home"); memory(h, do="revoke", project="home", topic="greenhouse", op="argmax", column="mul")
    memory(h, do="forget", key="Когда полив?"); assert table(h, BEST, CSV)[0] > 0
    memory(h, do="save"); lib.cortiq_free(h)
    # Words the model's own vocabulary does not hold, so a trace of them could only be ours.
    data, was = path.read_bytes(), source.read_bytes()
    for word in ("теплица", "plants in one bed", "Утром во вторник", "Когда полив"): assert word.encode() not in was and word.encode() not in data, word
    del was
    print("file size:", size, "->", len(data)); del data
    h = load(path); assert {k: v for k, v in memory(h, do="info").items()} == info; lib.cortiq_free(h)
mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)
print("ms, median:", {k: round(sorted(v)[len(v) // 2]) for k, v in took.items()}, "| peak RSS, MB:", round(mb))
print("PASS")
