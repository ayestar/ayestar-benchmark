"""One frozen evaluation. Keep AMB's dataset prompts, answerer, and scoring."""
import os, sys, json, time, threading, hashlib, fcntl, subprocess
from pathlib import Path
from regrade import ROOT, AMB, OUT, setup, MODEL, ANSWER, validate, load, rows, digest

SPLITS = {"lme": ("longmemeval","s"),"1m": ("beam","1m"),"10m": ("beam","10m"),"locomo": ("locomo","locomo10")}
PIN = "9905feb48f7f0a820629ac06a88b75ecfef77b7f"
PRODUCT = "7a447912ac40262b32a16f5d078a5f1d7491ef56"

def configure(name):
    ds, split = SPLITS[name]
    repo = Path(os.environ["AYESTAR_REPO"])
    for path, rev in ((repo,PRODUCT),(AMB,PIN)):
        if subprocess.check_output(["git","rev-parse","HEAD"],cwd=path,text=True).strip()!=rev:
            raise ValueError(f"Unexpected revision at {path}")
    setup()
    for key in ("WORKOS_ISSUER","MEM_MCP_RESOURCE","SYSTEM2_SECRET","OPENAI_BASE_URL","DATABASE_URL",
                "BEAM_DATA_PATH","BEAM_10M_DATA_PATH","LONGMEMEVAL_DATA_PATH","LOCOMO_DATA_PATH"):
        os.environ.pop(key,None)
    run_id="tracka2-"+name
    logs = ROOT/"private"/run_id
    logs.mkdir(exist_ok=True)
    os.environ.update(AYESTAR_RUN_ID=run_id, AYESTAR_LOG_DIR=str(logs),
        AYESTAR_DATABASE_URL="postgres://mem:mem@127.0.0.1:55432/mem",
        MEM_EMBEDDING_MODEL="text-embedding-3-small",
        AYESTAR_CAPTURE_MODEL="gpt-6-luna", AYESTAR_CAPTURE_EFFORT="low",
        AYESTAR_DREAMER_MODEL="openai/gpt-6-luna", AYESTAR_DREAM="1", AYESTAR_RECALL_LIMIT="40",
        OMB_ANSWER_LLM="gemini", OMB_ANSWER_MODEL=ANSWER.split(":")[1],
        OMB_JUDGE_LLM="gemini", OMB_JUDGE_MODEL=MODEL)
    return ds,split,run_id,logs

def main(name,grading_only=False):
    pilot = name=="pilot"
    ds,split,run_id,logs=configure("lme" if pilot else name)
    from memory_bench.dataset import get_dataset
    from memory_bench.llm.gemini import GeminiLLM
    from settlement import SettlingProvider
    from memory_bench.modes.rag import RAGMode
    from memory_bench.runner import EvalRunner
    dataset=get_dataset(ds)
    if ds=="beam":
        import beam_votes
        beam_votes.install(dataset,logs)
    if pilot:
        import functools
        dataset._load_raw=functools.lru_cache(maxsize=1)(dataset._load_raw)
    qs=rows(load(AMB/"data"/ds/split/"queries.json.gz"),"id")
    opts={}
    if pilot:
        cats=dataset.categories(split)
        opts=dict(category=",".join(cats),query_limit=4)
    source=dataset._cache_path(split) if ds=="beam" else dataset._data_path()
    queries=rows([vars(q) for q in dataset.load_queries(split)],"id")
    if queries.keys()!=qs.keys() or any(queries[k]["query"]!=q["query"] or queries[k]["gold_answers"]!=q["gold_answers"]
        or any(queries[k]["meta"].get(f)!=q["meta"].get(f) for f in ("question_type","category","question_category","rubric")) for k,q in qs.items()):
        raise ValueError("Dataset differs from the AMB reference questions")
    if pilot:
        qs={q.id:qs[q.id] for cat in cats for q in dataset.load_queries(split,category=cat,limit=4)}
        if len(qs)!=24:
            raise ValueError("Invalid pilot")
    if pilot and (logs/"pilot.json").exists():
        raise ValueError("Pilot already complete. Resume with lme.")
    manifest=dict(product=PRODUCT,amb=PIN,dataset=ds,split=split,data=digest(source),
                  adapter=digest(AMB/"src/memory_bench/memory/ayestar.py"),patch=digest(ROOT/"amb.patch"),
                  answer=ANSWER,judge=MODEL,units=int(os.getenv("AYESTAR_UNITS","4")),
                  opencode=subprocess.check_output(["opencode","--version"],text=True).strip())
    if ds=="locomo":
        manifest.update(renderer=digest(ROOT/"named_dialogue.py"),keywords=digest(ROOT/"hybrid.py"))
    path=OUT/(run_id+".json")
    if path.exists() and load(path)!=manifest:
        raise ValueError("Run configuration changed")
    path.write_text(json.dumps(manifest,indent=2))
    lock=threading.Lock()
    original=GeminiLLM._generate_raw
    def measured(self,*args,**kwargs):
        r=original(self,*args,**kwargs)
        m=r.usage_metadata
        with lock, (logs/"gemini.jsonl").open("a") as f:
            print(json.dumps(dict(model=self.model_id,version=r.model_version,
                prompt=m.prompt_token_count, cached=m.cached_content_token_count or 0,
                total=m.total_token_count, time=time.time())),file=f)
        return r
    GeminiLLM._generate_raw=measured
    if grading_only:
        if ds!="beam":
            raise ValueError("Expected BEAM")
        import transport,batch_track
        transport.install()
        prepared=logs/"batch"
        targets={batch_track.sha(q.id):q for q in dataset.load_queries(split)}
        if not {p.stem[6:] for p in prepared.glob("input-*.json")}<=targets.keys():
            raise ValueError("Unknown staged input")
        ready=threading.Event()
        ready.set()
        batch_track.consume(prepared,targets,dataset,ready)
        print("Recovered staged answers",name,flush=True)
        return
    if ds=="beam":
        from long_history import LongProvider
        provider=LongProvider()
        provider._record(dict(stage="long_history",code=digest(ROOT/"long_history.py")))
    elif ds=="locomo":
        from named_dialogue import NamedDialogue
        provider=NamedDialogue()
    else:
        provider=SettlingProvider()
    t=time.time()
    provider._record(dict(stage="run_start",name=name,settlement=digest(ROOT/"settlement.py"),
                          isolation=digest(ROOT/"isolation.patch")))
    try:
        runner=EvalRunner(ROOT/"private/outputs")
        if pilot:
            result=runner.run(dataset=dataset,split=split,memory=provider,
                mode=RAGMode(),run_name=run_id,skip_ingested=True,**opts)
        else:
            import transport
            transport.install()
            import batch_track
            result=batch_track.run(runner,dataset,split,provider,run_id,logs)
        path=ROOT/"private/outputs"/ds/run_id/"rag"/(split+".json")
        data=load(path)
        validate(data,qs)
        if pilot:
            (logs/"pilot.json").write_bytes(path.read_bytes())
        if data["judge_llm"]!="gemini:"+MODEL or data["mode"]!="rag":
            raise ValueError("Wrong model or mode")
        provider._record(dict(stage="run_end",seconds=time.time()-t,score=result.accuracy,raw=digest(path)))
        print(name,result.accuracy,flush=True)
    finally:
        provider.cleanup()

if __name__=="__main__":
    if sys.argv[1:]==["locomo"]:
        # Distinct networks, batch spool, MCP host and data. Serialize all LoCoMo writers.
        from continue_run import completed
        with (ROOT/"private/locomo.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not completed("locomo"):
                main("locomo")
        sys.exit(0)
    with (ROOT/"private/grading.lock").open("a") as grading:
        fcntl.flock(grading,fcntl.LOCK_EX)
        if sys.argv[2:]==["--grading-only"]:
            main(sys.argv[1],grading_only=True)
        else:
            with (ROOT/"private/eval.lock").open("a") as fd:
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if sys.argv[1]=="10m":
                    with (ROOT/"private/beam-recovery.lock").open("a") as repair:
                        fcntl.flock(repair,fcntl.LOCK_EX)
                        main("10m")
                else:
                    main(sys.argv[1])
