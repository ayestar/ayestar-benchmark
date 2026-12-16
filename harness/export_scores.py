"""Build the numeric release from the locally audited records. Offline only."""

import csv, json, hashlib
from regrade import ROOT, OUT, AMB, SOURCES, load, rows, digest, validate
from evaluate import SPLITS

p = OUT / "numeric"
p.mkdir(parents=True, exist_ok=True)
secondary = load(OUT / "locomo-secondary.json")
with (ROOT / "SOURCE_MATCHES.csv").open() as source:
    matches = rows(list(csv.DictReader(source)), "question_id")


def group(name, question):
    info = question["meta"]
    if name == "lme":
        return info["question_type"]
    if name == "1m":
        return info["question_category"]
    # The pinned AMB names differ from the original LoCoMo numeric mapping.
    return {
        "single-hop": "Multi-hop",
        "temporal": "Temporal",
        "multi-hop": "Open-domain",
        "open-domain": "Single-hop",
    }[info["category"]]


votes = rows(load(OUT / "1m-votes.json"))
sha = lambda value: hashlib.sha256(value.encode()).hexdigest()
sources = {}


def write_csv(filename, fields, records):
    with (p / filename).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields.split(), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def input_ref(file):
    sources[str(file.relative_to(ROOT))] = digest(file)


def control(tag, qs):
    f = AMB / "outputs" / (SOURCES[tag] + ".json.gz")
    g = OUT / (tag + ".jsonl")
    input_ref(f)
    input_ref(g)
    answers = validate(load(f), qs)
    grades = rows([json.loads(t) for t in g.read_text().splitlines()])
    if grades.keys() != qs.keys() or any(
        r["source"] != sources[str(f.relative_to(ROOT))] for r in grades.values()
    ):
        raise ValueError(tag)
    return {k: (v["score"], answers[k]["context_tokens"]) for k, v in grades.items()}


def main():
    history = []
    for name in ["lme", "locomo", "1m"]:
        ds, split = SPLITS[name]
        source = AMB / "data" / ds / split / "queries.json.gz"
        input_ref(source)
        qs = rows(load(source), "id")
        for suffix in ("-answers.json.gz", "-cost.json", "-usage.json.gz"):
            input_ref(OUT / (name + suffix))
        cfg = load(OUT / ("tracka2-" + name + ".json"))
        sources["dataset/" + ds + "/" + split] = cfg["data"]
        a = rows(load(OUT / (name + "-answers.json.gz")))
        archived = control("beam-1m" if name == "1m" else name + "-hindsight", qs)
        rag = control(name + "-hybrid", qs) if name != "1m" else {}
        if name == "lme":
            hybrid = rows(load(OUT / "hybrid-ayestar-lme.json")["results"])
            pilot = rows(load(OUT / "pilot-answers.json.gz"))
        lines = []
        for k in sorted(qs, key=sha):
            r = a[k]
            entry = dict(
                id=sha(k),
                category=group(name, qs[k]),
                history=sha(str(qs[k]["user_id"])),
                tokens=r["context_tokens"],
                ms=r["retrieve_time_ms"],
                reference=archived[k][0],
                reference_tokens=archived[k][1],
            )
            if name != "1m":
                entry.update(
                    correct=int(r["correct"]), rag=rag[k][0], rag_tokens=rag[k][1]
                )
            if name == "lme":
                h = hybrid[k]
                m = matches[k]
                entry.update(
                    hybrid=int(h["correct"]),
                    hybrid_ms=h["retrieve_time_ms"],
                    hybrid_tokens=h["context_tokens"],
                    pilot=int(k in pilot),
                    deferred=int(h["deferred"]),
                    abstention=int(k.endswith("_abs")),
                    sessions=m["gold_sessions"],
                    matched=m["matched_sessions"],
                    marked=m["marked_turns"],
                    found=m["matched_marked_turns"],
                    days=m["oldest_age_days"],
                )
            elif name == "locomo":
                entry.update(
                    second=int(
                        secondary["verdicts"][secondary["pairs"]["ayestar"][k]][
                            "correct"
                        ]
                    )
                )
            else:
                entry.update(
                    credit=r["score"],
                    votes=" ".join(str(t["score"]) for t in votes[k]["items"]),
                )
            lines.append(entry)
        write_csv(name + ".csv", " ".join(lines[0]), lines)
        events = load(OUT / (name + "-usage.json.gz"))["usage"]
        completed = {}
        for e in events:
            if e["stage"] == "start":
                completed[e["network"]] = []
            if e["stage"] == "capture":
                completed[e["network"]].append(e)
            if e["stage"] == "unit_complete":
                units = completed[e["network"]]
                if [sum(x[f] for x in units) for f in ("notes", "turns")] != e["state"][
                    :2
                ]:
                    raise ValueError("history mismatch")
        cap = [e for e in events if e["stage"] == "capture"]
        costs = load(OUT / (name + "-cost.json"))
        history.append(
            dict(
                run=name,
                histories=len(completed),
                documents=sum(map(len, completed.values())),
                capture_events=len(cap),
                notes=sum(e["notes"] for v in completed.values() for e in v),
                notes_logged=sum(e["notes"] for e in cap),
                memory_usd=costs["memory_per_history"] * len(completed),
                total_usd=costs["all_per_history"] * len(completed),
                additional_usd=(
                    load(OUT / "hybrid-ayestar-lme.json")["incremental_usd"]
                    if name == "lme"
                    else 0
                ),
            )
        )
    for f in [
        "hybrid-ayestar-lme.json",
        "hybrid-ayestar-pilot.json",
        "pilot-answers.json.gz",
        "1m-votes.json",
        "locomo-secondary.json",
    ]:
        input_ref(OUT / f)
    write_csv("costs.csv", " ".join(history[0]), history)
    (p / "sources.json").write_text(
        json.dumps(sources, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
