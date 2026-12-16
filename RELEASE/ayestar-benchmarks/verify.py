"""Verify the numeric release offline. Standard library only."""
import csv
import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

BASE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integrity():
    expected = {"README.md", "REPORT.md", "METHOD.md", "verify.py",
                "results/lme.csv", "results/locomo.csv", "results/1m.csv",
                "results/costs.csv", "results/sources.json"}
    checked = set()
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(name in expected and name not in checked, name)
        f = BASE / name
        require(not f.is_symlink() and BASE in f.resolve().parents, name)
        require(hashlib.sha256(f.read_bytes()).hexdigest() == digest, name)
        checked.add(name)
    require(checked == expected, "Incomplete manifest")


def table(name):
    with (BASE / "results" / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def timing(rows, prefix, expected):
    values = sorted(float(r[prefix + "ms"]) for r in rows)
    tokens = round(mean(int(r[prefix + "tokens"]) for r in rows))
    summary = (round(median(values), 2), values[math.ceil(.95 * len(rows)) - 1],
               sum(t < 1000 for t in values), tokens)
    require(summary == expected, "Timing or token summary")
    print("  median, p95 (ms), under 1s, mean tokens", summary)


def scores(rows, fields):
    for g in ["All", *sorted({r["category"] for r in rows})]:
        subset = [r for r in rows if g == "All" or r["category"] == g]
        results = [f"{k} {mean(float(r[k]) for r in subset):.2%}" for k in fields]
        print(f"  {g} ({len(subset)})", *results)


def main():
    integrity()
    lme, loco, beam = map(table, ("lme", "locomo", "1m"))
    for data, count, histories in [(lme, 500, 500), (loco, 1540, 10), (beam, 700, 35)]:
        require(len(data) == len({r["id"] for r in data}) == count, "Question coverage")
        require(len({r["history"] for r in data}) == histories, "History count")
        for row in data:
            require(all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("id", "history")), "ID")
            for k in ("correct", "rag", "second", "pilot", "abstention", "deferred", "hybrid"):
                require(k not in row or row[k] in ("0", "1"), k)
            require(0 <= float(row["reference"]) <= 1, "Reference")
    print("LongMemEval-S")
    scores(lme, ["correct", "hybrid", "reference", "rag"])
    require([total(lme, k) for k in ("correct", "hybrid", "reference", "rag")] ==
            [450, 457, 480, 395], "LongMemEval totals")
    changes = Counter(int(r["hybrid"]) - int(r["correct"]) for r in lme)
    require((changes[1], changes[-1]) == (18, 11), "Paired outcomes")
    for key, n, a, b in [("pilot", 24, 20, 20), ("deferred", 2, 2, 2), ("abstention", 30, 26, 27)]:
        subset = [r for r in lme if int(r[key])]
        require((len(subset), total(subset, "correct"), total(subset, "hybrid")) == (n, a, b), key)
    updates = [r for r in lme if r["category"] == "knowledge-update"]
    require((len(updates), total(updates, "abstention"), total(updates, "hybrid")) == (78, 6, 78), "Updates")
    eligible = [r for r in lme if not int(r["abstention"])]
    require([total(eligible, k) for k in ("sessions", "matched", "marked", "found", "hybrid")] ==
            [890, 883, 886, 823, 430], "Evidence totals")
    require(sum(r["sessions"] == r["matched"] for r in eligible) == 463, "Session coverage")
    marked = [r for r in eligible if int(r["found"]) > 0]
    require(len(marked) == 457 and total(marked, "hybrid") == 423, "Marked turns")
    for days in (7, 30, 90, 180):
        subset = [r for r in eligible if int(r["days"]) >= days]
        print(f"  {days}+ days", total(subset, "hybrid"), "/", len(subset))
    timing(lme, "", (3158.25, 15003.3, 7, 15079))
    timing(lme, "hybrid_", (549.35, 753.8, 494, 39543))
    print("LoCoMo")
    scores(loco, ["correct", "second", "reference", "rag"])
    require([total(loco, k) for k in ("correct", "second", "reference", "rag")] ==
            [1423, 1495, 1419, 1240], "LoCoMo totals")
    require(sum(r["correct"] == r["second"] == "1" for r in loco) == 1415, "Two judges")
    print("  Mean archived context", round(mean(int(r["reference_tokens"]) for r in loco)))
    timing(loco, "", (368.3, 452.7, 1527, 14617))
    print("BEAM 1M")
    require(len(set(r["category"] for r in beam)) == 10 and
            set(Counter(r["category"] for r in beam).values()) == {70}, "BEAM coverage")
    count = 0
    for r in beam:
        votes = [float(v) for v in r["votes"].split()]
        require(votes and set(votes) <= {0, .5, 1}, "Invalid vote")
        require(math.isclose(mean(votes), float(r["credit"])), "Question credit")
        count += len(votes)
    require(count == 2415 and [round(mean(float(r[k]) for r in beam)*100, 2)
                              for k in ("credit", "reference")] == [63.81, 77.76], "BEAM totals")
    scores(beam, ["credit", "reference"])
    timing(beam, "", (680.05, 2282.3, 659, 35649))
    costs = {r["run"]: r for r in table("costs")}
    c = costs["lme"]
    require([int(c[k]) for k in ("documents", "capture_events", "notes", "notes_logged")] ==
            [23867, 26022, 112495, 122504], "Capture accounting")
    print("LongMemEval memory cost per 1,000 final sessions",
          round(1000 * float(c["memory_usd"]) / int(c["documents"]), 2))
    print("All checks passed.")


if __name__ == "__main__":
    main()
