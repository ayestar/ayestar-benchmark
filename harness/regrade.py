"""Re-grade pinned AMB outputs without re-running ingestion or generating answers."""
import gzip, hashlib, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
AMB = ROOT / "private/amb"
OUT = ROOT / "results"
MODEL = "gemini-3.1-flash-lite"
ANSWER = "gemini:gemini-3.1-pro-preview"
SOURCES = {
    "lme-hindsight": "longmemeval/hindsight/rag/s",
    "lme-hybrid": "longmemeval/hybrid-search/rag/s",
    "beam-1m": "beam/hindsight/single-query/1m",
    "beam-10m": "beam/hindsight/single-query/10m",
    "locomo-hindsight": "locomo/locomo-hindsight/rag/locomo10",
    "locomo-hybrid": "locomo/hybrid-search/rag/locomo10",
}
lock = threading.Lock()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return json.load(f)

def rows(data, field="query_id"):
    by_id = {r[field]: r for r in data}
    if len(by_id) != len(data) or not by_id:
        raise ValueError("Missing rows or duplicate IDs")
    return by_id

def validate(run, qs):
    if run["oracle"] or run["answer_llm"] != ANSWER:
        raise ValueError("Oracle or model mismatch")
    raw = rows(run["results"])
    if raw.keys() != qs.keys() or run["total_queries"] != len(qs):
        raise ValueError("Question set mismatch")
    for key, r in raw.items():
        q = qs[key]
        if any(q[k] != r[k] for k in ("query", "gold_answers")) or any(
            q["meta"].get(k) != r["meta"].get(k) for k in ("question_type", "question_category", "category", "rubric")
        ):
            raise ValueError(f"Question, category or rubric mismatch for {key}")
    return raw

def setup():
    from dotenv import dotenv_values
    key = os.getenv("GEMINI_API_KEY") or dotenv_values(Path(os.environ["AYESTAR_REPO"])/".env")["GEMINI_API_KEY"]
    os.environ["GOOGLE_API_KEY"] = key
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("OMB_SEED", None)

def regrade(name):
    from memory_bench.dataset import get_dataset
    from memory_bench.judge import GeminiJudge
    from memory_bench.llm.gemini import GeminiLLM
    path = AMB / "outputs" / (SOURCES[name]+".json.gz")
    run = load(path)
    dataset, split = run["dataset"], run["split"]
    qs = rows(load(AMB / "data" / dataset / split / "queries.json.gz"), "id")
    raw = validate(run, qs)
    ds = get_dataset(dataset)
    source = digest(path)
    target = OUT / (name+".jsonl")
    done = rows([json.loads(l) for l in target.read_text().splitlines()]) if target.exists() and target.stat().st_size else {}
    if not done.keys() <= raw.keys() or any(v["source"]!=source or v["judge"]!=MODEL for v in done.values()):
        raise ValueError("Stale regrade")
    local = threading.local()
    class Checked(GeminiLLM):
        def generate(self, *args, **kwargs):
            try:
                data = super().generate(*args, **kwargs)
                if "correct" in data and type(data["correct"]) is not bool:
                    raise ValueError("Non-Boolean verdict")
                if dataset=="beam" and data.get("score") not in (0,.5,1):
                    raise ValueError("Invalid rubric score")
                local.verdicts.append(data)
                return data
            except Exception as exc:
                local.error = exc  # AMB BEAM catches judge errors and returns zero
                raise
    llm = Checked(MODEL)
    judge = GeminiJudge(llm)
    def one(r):
        local.error, local.verdicts = None, []
        meta = r["meta"]
        if not r["context"]:
            score = 0
        elif dataset == "beam":
            score = ds.score_result(SimpleNamespace(**r), llm)
            if local.error:
                raise local.error
            if not local.verdicts:
                raise ValueError("No rubric scores")
        else:
            fn = ds.get_judge_prompt_fn(meta.get("question_type") or meta.get("category"), meta) if hasattr(ds,"get_judge_prompt_fn") else ds.build_judge_prompt
            score = int(judge.score(r["query"],r["answer"],r["gold_answers"],fn).correct)
        data = dict(query_id=r["query_id"], judge=MODEL, source=source, score=score, verdicts=local.verdicts)
        with lock, target.open("a") as f:
            print(json.dumps(data),file=f)
    print(name,"remaining",len(raw)-len(done),flush=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(one,(r for k,r in raw.items() if k not in done)))
    scores=rows([json.loads(l) for l in target.read_text().splitlines()])
    print(name,len(scores),sum(r["score"] for r in scores.values())/len(scores),flush=True)

if __name__=="__main__":
    setup()
    for name in sys.argv[1:]:
        regrade(name)
