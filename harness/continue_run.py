"""Identify finished splits when resuming the LoCoMo runner."""

from regrade import ROOT
from report import jsonlines


def completed(split):
    name = "lme" if split == "pilot" else split
    path = ROOT / "private" / ("tracka2-" + name) / "usage.jsonl"
    if not path.exists():
        return False
    current = None
    for r in jsonlines(path):
        if r["stage"] == "run_start":
            current = r["name"]
        if r["stage"] == "run_end" and current == split:
            return True
    return False
