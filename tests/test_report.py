"""Check the reported tables independently of the release verifier."""

import csv
from decimal import Decimal
from pathlib import Path
from statistics import mean
import unittest

BASE = Path(__file__).resolve().parents[1]
EDITION = BASE / "RELEASE/ayestar-benchmarks"


def rows(name):
    with (EDITION / "results" / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def report_table(section):
    text = (EDITION / "REPORT.md").read_text().split("## " + section + "\n", 1)[1]
    table = text.split("\n|", 1)[1].split("\n\n", 1)[0]
    return {
        cells[0]: cells[1:]
        for line in table.splitlines()[2:]
        if (cells := [c.strip().replace("**", "") for c in line.strip("|").split("|")])
    }


class Tables(unittest.TestCase):
    def compare(self, dataset, section, labels, fields):
        data = rows(dataset)
        table = report_table(section)
        self.assertEqual(set(labels), {r["category"] for r in data})
        self.assertEqual(set(table), set(labels.values()) | {"All"})
        for category, title in [*labels.items(), (None, "All")]:
            group = [r for r in data if category is None or r["category"] == category]
            expected = [] if dataset == "1m" else [f"{len(group):,}"]
            for field in fields:
                values = [float(r[field]) for r in group]
                expected.append(f"{mean(values):.2%}")
            self.assertEqual(expected, table[title], title)

    def test_longmemeval(self):
        labels = {
            "knowledge-update": "Knowledge updates",
            "temporal-reasoning": "Temporal reasoning",
            "single-session-user": "User facts",
            "single-session-assistant": "Assistant statements",
            "multi-session": "Multiple sessions",
            "single-session-preference": "Preferences",
        }
        self.compare(
            "lme", "LongMemEval-S", labels, ["correct", "hybrid", "reference", "rag"]
        )

    def test_locomo(self):
        labels = {s: s for s in ("Multi-hop", "Temporal", "Open-domain", "Single-hop")}
        self.compare("locomo", "LoCoMo", labels, ["correct", "reference", "rag"])

    def test_beam(self):
        labels = {
            r["category"]: r["category"].replace("_", " ").capitalize()
            for r in rows("1m")
        }
        labels.update(
            knowledge_update="Knowledge updates",
            multi_session_reasoning="Multi-session reasoning",
        )
        self.compare("1m", "BEAM 1M", labels, ["credit", "reference"])

    def test_costs(self):
        costs = {r["run"]: r for r in rows("costs")}
        self.assertEqual(set(costs), {"locomo", "1m", "lme"})
        for name, amounts in {
            "lme": ("157.97", "175.97"),
            "locomo": ("5.65", "37.26"),
            "1m": ("54.74", "91.82"),
        }.items():
            actual = tuple(
                f"{Decimal(costs[name][k]):.2f}" for k in ("memory_usd", "total_usd")
            )
            self.assertEqual(amounts, actual)
        lme = costs["lme"]
        self.assertEqual(int(lme["capture_events"]) - int(lme["documents"]), 2155)
        self.assertEqual(
            round(Decimal(lme["memory_usd"]) * 1000 / int(lme["documents"]), 2),
            Decimal("6.62"),
        )
        self.assertEqual(
            round(Decimal(lme["total_usd"]) + Decimal(lme["additional_usd"]), 2),
            Decimal("201.24"),
        )
