"""Paired retrieval-only evaluation. Reuse exactly the settled Track A memory."""
import fcntl,json,os,re,sys,time,threading,statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from regrade import AMB,ROOT,OUT,MODEL,ANSWER,digest,load,rows
from evaluate import configure
from memory_bench.dataset import get_dataset
from memory_bench.llm.gemini import GeminiLLM
from batch_track import stage,consume,save,sha
from hybrid import Hybrid,BUDGET,LIMIT

def cohort(ds,split,pilot):
    questions={q.id:q for q in ds.load_queries(split)}
    if pilot:
        keys=[q.id for cat in ds.categories(split) for q in ds.load_queries(split,category=cat,limit=4)]
        if len(keys)!=24 or len(set(keys))!=24:
            raise ValueError("Invalid pilot")
        questions={k:questions[k] for k in keys}
    return questions

def main(name,variant):
    pilot=name=="pilot"
    ds,split,run_id,base=configure("lme" if pilot else name)
    dataset=get_dataset(ds)
    questions=cohort(dataset,split,pilot)
    folder=base.parent/run_id.replace("tracka2-",variant+"-")
    folder.mkdir(exist_ok=True)
    store=folder/"batch"
    store.mkdir(exist_ok=True)
    os.environ.update(AYESTAR_LOG_DIR=str(folder),AYESTAR_UNITS="2")
    conf=dict(variant=variant,budget=BUDGET,limit=LIMIT,base=digest(OUT/(run_id+".json")),
              code=digest(ROOT/"hybrid.py"),batch=digest(ROOT/"batch_track.py"),answer=ANSWER,judge=MODEL)
    frozen=OUT/(folder.name+".json")
    if frozen.exists() and load(frozen)!=conf:
        raise ValueError("Configuration changed")
    save(frozen,conf)
    targets={sha(k):v for k,v in questions.items()}
    if pilot and any(p.stem[6:] not in targets for p in store.glob("input-*.json")):
        raise ValueError("Pilot must precede full run")
    original=GeminiLLM._generate_raw
    lock=threading.Lock()
    def measured(self,*args,**kwargs):
        r=original(self,*args,**kwargs)
        m=r.usage_metadata
        with lock,(folder/"judge.jsonl").open("a") as f:
            print(json.dumps(dict(model=self.model_id,version=r.model_version,
                prompt=m.prompt_token_count,cached=m.cached_content_token_count or 0,
                total=m.total_token_count,time=time.time())),file=f)
        return r
    GeminiLLM._generate_raw=measured
    if (Path(os.environ["AYESTAR_BIN_DIR"])/"candidate.sha256").exists():
        raise ValueError("Unexpected overlay")
    provider=Hybrid()
    wave="--wave" in sys.argv
    if wave:
        if name!="lme":
            raise ValueError("Waves only supported on LongMemEval")
        pending={k:q for k,q in targets.items() if not (store/("grade-"+k+".json")).exists()}
        ready={k:q for k,q in pending.items() if (base/(provider._network(q.user_id)+".complete")).exists()}
        if not ready and pending:
            return
        # Previous inputs first, followed by the next completed histories in AMB order.
        keys=sorted(ready,key=lambda k:not (store/("input-"+k+".json")).exists())
        if pending:
            targets={k:ready[k] for k in keys[:36]}
    def prepare(pair):
        key,q=pair
        f=store/("input-"+key+".json")
        if f.exists():
            if load(f)["query_id"]!=q.id:
                raise ValueError("Stale input")
            return
        marker=base/(provider._network(q.user_id)+".complete")
        record=load(marker)
        with provider._unit(q.user_id) as unit:
            if (record["network"]!=unit.network or record["state"]!=provider._state(unit)
                or (record["state"][-1] and not record.get("deferred"))):
                raise ValueError("Source history not ready")
            stage(dataset,split,q,provider,f)
    try:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(prepare,targets.items()))
    finally:
        provider.cleanup()
    print(time.ctime(),"staged",len(targets),flush=True)
    finished=threading.Event()
    finished.set()
    import transport
    transport.install()
    consume(store,targets,dataset,finished)
    if wave:
        targets={sha(k):v for k,v in questions.items()}
        if any(not (store/("grade-"+k+".json")).exists() for k in targets):
            return
    answers=[]
    usage=[]
    for key,q in targets.items():
        grade=load(store/("grade-"+key+".json"))
        receipt=load(store/("answer-"+key+".json"))
        if grade["query_id"]!=q.id or grade["query"]!=q.query or grade["gold_answers"]!=q.gold_answers or grade["answer"]!=receipt["data"]["answer"] or receipt["usage"]["input_sha256"]!=digest(store/("input-"+key+".json")):
            raise ValueError("Response does not match input")
        usage.append(receipt["usage"])
        row={k:grade[k] for k in ("query_id","answer","judge_reason","correct","score","context_tokens","retrieve_time_ms")}
        row["deferred"]=bool(load(base/(provider._network(q.user_id)+".complete")).get("deferred"))
        answers.append(row)
    rows(answers)
    judges=[json.loads(line) for line in (folder/"judge.jsonl").read_text().splitlines()]
    tokens=[int(v) for f in folder.glob("*.servers.log") for v in re.findall(r"AMB_EMBED text-embedding-3-small (\d+)",f.read_text())]
    if not tokens or len(usage)!=len(questions):
        raise ValueError("Missing telemetry")
    def cost(r,a,b):
        return (a*(r["prompt"]-.9*r["cached"])+b*(r["total"]-r["prompt"]))/1e6
    incremental=sum(cost(r,1,6) for r in usage)+sum(cost(r,.25,1.5) for r in judges)+.02*sum(tokens)/1e6
    score=statistics.mean(r["score"] if r["score"] is not None else int(r["correct"]) for r in answers)
    result=dict(configuration=conf,results=answers,usage=usage,judges=judges,embeddings=tokens,
        incremental_usd=incremental,score=score,mean_context=statistics.mean(r["context_tokens"] for r in answers))
    out=OUT/(variant+"-ayestar-"+name+".json")
    if out.exists() and load(out)!=result:
        raise ValueError("Do not overwrite a different result")
    save(out,result)
    print(time.ctime(),name,len(answers),score,result["mean_context"],incremental)

if __name__=="__main__":
    with (ROOT/"private/hybrid.lock").open("a") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1], "hybrid")

