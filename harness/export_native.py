"""Export finished Ayestar runs without requiring historical comparator scores."""
import gzip
import hashlib
import json
from pathlib import Path

from evaluate import SPLITS
from regrade import AMB, ROOT, OUT, digest, load, rows, validate
from report import cost


def export(cohort):
    name = "lme" if cohort == "pilot" else cohort
    dataset, split = SPLITS[name]
    run_id = "tracka2-" + name
    logs = ROOT / "private" / run_id
    if cohort == "pilot":
        path = logs / "pilot.json"
    else:
        path = ROOT / "private/outputs" / dataset / run_id / "rag" / (split + ".json")
    reference = rows(load(AMB / "data" / dataset / split / "queries.json.gz"), "id")
    if cohort == "pilot":
        import collections
        counts = collections.Counter()
        subset = {}
        for key, q in reference.items():
            category = q["meta"]["question_type"]
            counts[category] += 1
            if counts[category] <= 4:
                subset[key] = q
        if len(subset) != 24:
            raise ValueError("Unexpected pilot")
        reference = subset
    answers = validate(load(path), reference)
    costs = cost(logs, cohort, len({r["user_id"] for r in reference.values()}))
    if digest(path) != costs["raw"]:
        raise ValueError("Cohort does not match its completion record")
    result = []
    for key, row in answers.items():
        network = "amb-" + run_id + "-" + hashlib.sha256(reference[key]["user_id"].encode()).hexdigest()[:24]
        batch = logs / "batch" / ("answer-" + hashlib.sha256(key.encode()).hexdigest() + ".json")
        fields = ("query_id", "answer", "judge_reason", "correct", "score", "context_tokens", "retrieve_time_ms")
        result.append(dict({k: row.get(k) for k in fields},
                           deferred=network in costs["deferred"],
                           route="batch" if cohort != "pilot" and batch.is_file() else "standard"))
    if sum(r["route"] == "batch" for r in result) != costs["batch_answers"]:
        raise ValueError("Unexpected route counts")
    dest = OUT / (cohort + "-answers.json.gz")
    if dest.exists() and load(dest) != result:
        raise ValueError("Conflicting saved answers")
    if not dest.exists():
        with gzip.open(dest, "wt", encoding="utf-8") as f:
            json.dump(result, f)
    if name == "1m":
        from beam_votes import publish
        publish(name)
    print(cohort, len(result), "answers exported")


if __name__ == "__main__":
    import sys
    for item in sys.argv[1:] or ["pilot", "lme", "locomo", "1m"]:
        if item not in ("pilot", "lme", "locomo", "1m"):
            raise ValueError("Choose a complete native cohort")
        export(item)

