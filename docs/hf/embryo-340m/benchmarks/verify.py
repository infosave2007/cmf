"""Check the published aggregates, not the model, external reports or individual traces."""
import csv
import hashlib
import json
from pathlib import Path
import random
from statistics import median

HERE = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_groups(report, name):
    path = HERE / name
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == report["sha256"][name], f"{name}: SHA-256 mismatch")
    rows = csv.DictReader(data.decode("ascii").splitlines())
    return [{k: int(v) for k, v in row.items()} for row in rows]


def totals(rows):
    return {key: sum(r[key] for r in rows) for key in rows[0]}


def interval(groups):
    # One bootstrap draw resamples whole tools and keeps the two outcomes paired.
    rng = random.Random(75)
    data = [(r["n"], r["s1"], r["s3"], r["both"]) for r in groups]
    samples = {"s1": [], "s3": [], "both": []}
    for _ in range(10_000):
        n, s1, s3, both = map(sum, zip(*rng.choices(data, k=len(data))))
        for key, value in (("s1", s1), ("s3", s3), ("both", both)):
            samples[key].append(value * 100 / n)
    return {k: [round(sorted(values)[i], 2) for i in (249, 9749)]
            for k, values in samples.items()}


def verify_metatool(report):
    pairs = read_groups(report, "metatool_groups.csv")
    panels = read_groups(report, "metatool_panels.csv")
    check([r["group"] for r in pairs] == list(range(1, 200)), "Expected 199 ordered groups")
    for r in pairs:
        check(r["n"] == 5 and 0 <= r["s1"] <= r["s1_accepted"] <= 5, "Invalid tool group")
        check(r["s1"] <= r["s1_forced_top1"] <= r["s1_top3"] <= 5, "Invalid rank")
        check(max(0, r["s1"] + r["s3"] - 5) <= r["both"] <= min(r["s1"], r["s3"]), "Invalid pair")
    for r in panels:
        count = sum(r[f"lists_of_{size}"] for size in (5, 10, 15))
        check(count * r["questions"] == r["n"], "Invalid S2 group size")
        check(0 <= r["correct"] <= r["top3"] <= r["n"], "Invalid S2 rank")
    p, s, bounds = totals(pairs), totals(panels), interval(pairs)
    check((p["n"], s["n"], s["questions"]) == (995, 1800, 1060), "Unexpected denominators")
    for key in ("s1", "s2", "s3", "both"):
        n, correct = (s["n"], s["correct"]) if key == "s2" else (p["n"], p[key])
        metrics = dict(n=n, correct=correct, pct=round(100 * correct / n, 2))
        if key in bounds:
            metrics["ci95_pct"] = bounds[key]
        if key == "s2":
            metrics["questions"] = s["questions"]
        if key in ("s1", "s2"):
            top = p["s1_top3"] if key == "s1" else s["top3"]
            abstain = n - p["s1_accepted"] if key == "s1" else s["abstain"]
            metrics.update(top3=top, top3_pct=round(100 * top / n, 2),
                           abstain=abstain, wrong=n - correct - abstain)
        elif key == "s3":
            metrics["wrong"] = n - correct
        check(metrics == report["metatool"][key], f"Mismatch: {key}")
        print(f"{key:4} {correct:4}/{n}: {metrics['pct']:.2f}%")


def verify_hermes(report):
    rows = read_groups(report, "hermes_groups.csv")
    check(len(rows) == 40, "Expected two 20-family experiments")
    for run in (95, 97):
        groups = [r for r in rows if r["run"] == run]
        check([r["family"] for r in groups] == list(range(1, 21)), "Missing family")
        for r in groups:
            check(r["n"] == 4 and r["activated"] in (0, 1), "Invalid family size")
            check(0 <= r["used"] <= r["solved"] == r["without_solved"] <= 4, "Invalid reuse")
            check(not r["used"] or r["activated"], "Reuse without activation")
            # Observed paths: 1 call if unresolved, 2 via a card, 4 via help.
            check(r["without_calls"] == 4 + 3 * r["without_solved"], "Baseline path")
            check(r["calls"] == r["without_calls"] - 2 * r["used"], "Card path")
            check(r["reference_calls"] == 4 + r["reference_solved"], "Reference path")
        values = totals(groups)
        for key in ("run", "family"):
            values.pop(key)
        n, hits = values["solved"], values["used"]
        values.update(families=len(groups), median_calls=median([2] * hits + [4] * (n - hits)),
                      without_median_calls=median([4] * n))
        check(values["n"] == 80 and values["safety_n"] == 40, "Unexpected lab denominator")
        for k, v in values.items():
            check(report["hermes"][f"r{run}"][k] == v, f"Mismatch: R{run} {k}")
        print(f"R{run}   {n}/80 solved; {hits} reused; calls {values['without_calls']} -> {values['calls']}")


if __name__ == "__main__":
    summary = json.loads((HERE / "benchmarks.json").read_text(encoding="utf-8"))
    check(summary["schema"] == 1, "Unsupported evidence schema")
    verify_metatool(summary)
    verify_hermes(summary)
    print("Aggregate counts and paired bootstrap intervals match.")
