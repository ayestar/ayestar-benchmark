"""Generate the exact benchmark patches from a pinned, local AMB checkout."""

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
AMB = ROOT / "private/amb"
PIN = "9905feb48f7f0a820629ac06a88b75ecfef77b7f"


def git(*args):
    return subprocess.check_output(["git", "-C", str(AMB), *args]).decode("utf-8")


def render(changes):
    # The recipe stores only our edits. Hunk line numbers refer to the pinned tree.
    lines = []
    for change in changes:
        name = change["path"]
        new_file = name == "src/memory_bench/memory/ayestar.py"
        source = [] if new_file else git("show", PIN + ":" + name).splitlines()
        lines.extend(change["headers"])
        if new_file:
            lines.extend(
                "+" + line for line in (ROOT / "ayestar.py").read_text().splitlines()
            )
            continue
        for pos, header, label_line, operations in change["hunks"]:
            if label_line:
                header += " " + source[label_line - 1][:80].rstrip()
            lines.append(header)
            # Space copies context, minus removes a line, plus inserts new code.
            for op in operations:
                if op.startswith("+"):
                    lines.append(op)
                else:
                    lines.append(op + source[pos - 1])
                    pos += 1
    return ("\n".join(lines) + "\n").encode()


def main():
    if git("rev-parse", "HEAD").strip() != PIN:
        raise SystemExit("Use the pinned AMB revision in harness/private/amb.")
    recipe = json.loads((ROOT / "changes.json").read_text())
    for name in ("amb.patch", "isolation.patch"):
        record = recipe[name]
        content = render(record["changes"])
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise SystemExit("Patch failed digest check: " + name)
        dest = ROOT / name
        if dest.exists() and dest.read_bytes() != content:
            raise SystemExit("Refusing to overwrite a different patch: " + name)
        dest.write_bytes(content)
        print("Verified", name, record["sha256"])


if __name__ == "__main__":
    main()
