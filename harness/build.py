"""Build only in a temporary directory. Log embedding usage via a Go source overlay."""
import json, os, subprocess, sys
from pathlib import Path

repo = Path(os.environ["AYESTAR_REPO"]).resolve()
temp = Path(sys.argv[1]).resolve()
if repo == temp or repo in temp.parents:
    raise ValueError("Build outside the product repository")
source = repo / "system/2/core/wiki/openai_embeddings.go"
original = source.read_text()
modified = original.replace("var output struct {", """var output struct {
        Usage struct { Total int `json:"total_tokens"` } `json:"usage"`""").replace(
    "if len(output.Data) != len(inputs) {",
    """fmt.Fprintf(os.Stderr, "AMB_EMBED %s %d\\n", e.model, output.Usage.Total)
    if len(output.Data) != len(inputs) {""")
if "AMB_EMBED" not in modified or "total_tokens" not in modified:
    raise ValueError("Unexpected product source")
overlay = temp / "overlay.json"
copy = temp / source.name
copy.write_text(modified)
overlay.write_text(json.dumps({"Replace": {str(source):str(copy)}}))
for n in ("1","2"):
    subprocess.run(["go","build","-overlay",str(overlay),"-o",str(temp/("system"+n)),"."],
                   cwd=repo/"system"/n/"mcp",check=True)
