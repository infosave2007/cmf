"""Graders of the Embryo-340M Space: the same checks as the measured runs.

BFCL: the bench's own call matcher (values, names, every argument; order-free for parallel calls).
Agent tasks: the answer of the loop against the answers a sandbox accepted, the number for a table task.
IFEval: Google's checker package (ifeval_pkg, Apache-2.0), strict mode.
"""
import itertools
import json
import math
import re

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.S)


def split_think(raw):
    """(reasoning, visible answer) of one turn, as the bench splits it."""
    text = raw
    for tok in ("<|im_end|>", "<|endoftext|>"):
        if tok in text:
            text = text.split(tok, 1)[0]
    text = text.strip()
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        return pre.replace("<think>", "").strip(), post.strip()
    if text.startswith("<think>"):
        return text[len("<think>"):].strip(), ""
    return "", text


# ---- BFCL

def _norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def values_match(pred, allowed):
    for cand in allowed:
        if cand == "" and (pred is None or pred == ""):
            return True
        if isinstance(cand, bool):
            if isinstance(pred, bool) and pred is cand:
                return True
            continue
        if isinstance(cand, (int, float)):
            try:
                if not isinstance(pred, bool) and math.isclose(float(str(pred).strip()), float(cand), rel_tol=1e-5, abs_tol=1e-6):
                    return True
            except ValueError:
                pass
            continue
        if isinstance(cand, str):
            if isinstance(pred, str) and _norm(pred) == _norm(cand):
                return True
            continue
        if isinstance(cand, list):
            if isinstance(pred, list) and len(pred) == len(cand) and all(values_match(p, [c]) for p, c in zip(pred, cand)):
                return True
            continue
        if isinstance(cand, dict):
            if isinstance(pred, dict) and set(pred) == set(cand) and all(values_match(pred[k], [cand[k]]) for k in cand):
                return True
            continue
        if pred == cand:
            return True
    return False


def call_matches(call, spec, names):
    if len(spec) != 1:
        return False
    fn, args = next(iter(spec.items()))
    got = call.get("arguments")
    if call.get("name") != fn or fn not in names or not isinstance(got, dict):
        return False
    if any(k not in args for k in got):
        return False
    for k, allowed in args.items():
        if k not in got:
            if "" in allowed:
                continue
            return False
        if not values_match(got[k], allowed):
            return False
    return True


def tool_calls(visible):
    calls, valid = [], True
    found = list(TOOL_CALL_RE.finditer(visible))
    for m in found:
        try:
            obj = json.loads(m.group(1))
        except ValueError:
            valid = False
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
            calls.append({"name": obj["name"], "arguments": obj["arguments"]})
        else:
            valid = False
    if visible.count("<tool_call>") > len(calls):
        valid = False
    return calls, valid


def grade_bfcl(case, visible):
    calls, valid = tool_calls(visible)
    gt = case["ground_truth"]
    names = {f["name"] for f in case["functions"]}
    if case["subset"] == "irrelevance":
        return valid and not calls and bool(visible.strip()), calls
    if not valid or len(calls) != len(gt) or not gt:
        return False, calls
    for order in itertools.permutations(range(len(calls))):
        if all(call_matches(calls[order[i]], gt[i], names) for i in range(len(gt))):
            return True, calls
    return False, calls


# ---- agent tasks

def plain_answer(text):
    text = THINK_RE.sub("", text.replace("<|im_end|>", "")).strip()
    line = next((l.strip() for l in text.splitlines() if l.strip()), "")
    return re.sub(r"^\$\s+", "", line.strip("`").strip())


def grade_agent(case, answer):
    a = " ".join(answer.split())
    if case["cat"] == "arith":
        try:
            return float(a.replace(",", "")) == float(case["accept"][0])
        except ValueError:
            pass  # a name, not a number ("Which file has the most lines?"): compared as text below
    return any(a == " ".join(x.split()) for x in case["accept"])


# ---- IFEval

def grade_ifeval(case, visible):
    from ifeval_pkg import evaluation_lib as ev
    inp = ev.InputExample(key=int(case["id"]), instruction_id_list=case["instruction_id_list"], prompt=case["user"], kwargs=case["kwargs"])
    out = ev.test_instruction_following_strict(inp, {case["user"]: visible})
    return bool(out.follow_all_instructions), [bool(x) for x in out.follow_instruction_list]
