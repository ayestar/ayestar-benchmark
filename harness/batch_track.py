"""Checkpoint AMB's exact retrieval and prompt, then answer over Gemini Batch."""
import collections, hashlib, json, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from google import genai
from google.genai import types
from memory_bench.judge import GeminiJudge
from memory_bench.llm.gemini import GeminiLLM
from memory_bench.models import EvalSummary, QueryResult
from memory_bench.modes.rag import RAGMode, _OPEN_SCHEMA
from memory_bench.utils import count_tokens
from regrade import ANSWER, MODEL, load, digest, rows, validate

def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()

def save(path, record):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,ensure_ascii=False))
    tmp.replace(path)

class Recorder:
    def generate(self,prompt,schema):
        if schema != _OPEN_SCHEMA or hasattr(self,"prompt"):
            raise ValueError("Unexpected AMB answer request")
        self.prompt=prompt
        # No answer is saved or judged at this point.
        return dict(answer="",reasoning="")

def stage(dataset,split,q,memory,path):
    def render(query,context,meta=None):
        return dataset.build_rag_prompt(query,context,dataset.task_type,split,None,meta)
    target=Recorder()
    result=RAGMode(target).answer(q.query,memory,task_type=dataset.task_type,
        user_id=q.user_id,meta={**q.meta,"_prompt_fn":render})
    save(path,dict(query_id=q.id,prompt=target.prompt,context=result.context,
                   retrieve_time_ms=result.retrieve_time_ms,tokens=count_tokens(target.prompt)))

def request(prompt,key):
    config=types.GenerateContentConfig(response_mime_type="application/json",
        response_schema=GeminiLLM._build_schema(_OPEN_SCHEMA),temperature=0.)
    return types.InlinedRequest(contents=[types.Content(role="user",
        parts=[types.Part.from_text(text=prompt)])],metadata={"key":key},config=config)

def accept(store,job,items):
    outputs=rows([dict(key=(r.metadata or {}).get("key"),item=r) for r in items],"key")
    if outputs.keys()!=job["inputs"].keys():
        raise ValueError("Unexpected response IDs")
    for key,info in job["inputs"].items():
        p=store/("input-"+key+".json")
        if digest(p)!=info:
            raise ValueError("Input changed after enqueue")
        dest=store/("answer-"+key+".json")
        if dest.exists():
            continue
        item=outputs[key]["item"]
        if item.error or not item.response:
            raise RuntimeError(f"Failed Batch row {key}: {item.error}")
        response=item.response
        m=response.usage_metadata
        if not m or not m.total_token_count or not m.prompt_token_count:
            raise ValueError("Missing Batch usage")
        data=json.loads(response.text)
        if any(type(data.get(k))!=str for k in _OPEN_SCHEMA.required):
            raise ValueError("Invalid structured answer")
        usage=dict(route="batch",model=ANSWER,version=response.model_version,
            key=key,prompt=m.prompt_token_count,cached=m.cached_content_token_count or 0,
            total=m.total_token_count,time=time.time(),input_sha256=info)
        save(dest,dict(data=data,usage=usage))

def dispatch(client,store,files):
    inputs={f.stem[6:]:digest(f) for f in files}
    label="ayestar-"+sha(json.dumps(inputs,sort_keys=True))[:32]
    path=store/("job-"+label+".json")
    if path.exists():
        raise RuntimeError("Submission already attempted")
    prompts=[load(f) for f in files]
    job=dict(display_name=label,inputs=inputs,model=ANSWER,tokens=sum(p["tokens"] for p in prompts))
    payload=[request(p["prompt"],k) for p,k in zip(prompts,inputs,strict=True)]
    # Create is not idempotent. Persist intent before making exactly one POST.
    save(path,job)
    result=client.batches.create(model=ANSWER.split(":")[1],src=payload,config={"display_name":label})
    save(path,dict(job,name=result.name))
    print(time.ctime(),"enqueued",label,len(files),flush=True)

def tick(client,store,flush):
    reserved=set()
    pending=0
    for path in sorted(store.glob("job-*.json")):
        job=load(path)
        if job["model"]!=ANSWER or reserved.intersection(job["inputs"]):
            raise RuntimeError("Conflicting jobs")
        reserved.update(job["inputs"])
        if job.get("done"):
            continue
        if not job.get("name"):
            matches=[b for b in client.batches.list() if b.display_name==job["display_name"]]
            if len(matches)!=1:
                raise RuntimeError("Ambiguous submission. Inspect provider job list before resuming.")
            job["name"]=matches[0].name
            save(path,job)
        r=client.batches.get(name=job["name"])
        if r.state.name=="JOB_STATE_SUCCEEDED":
            accept(store,job,r.dest.inlined_responses)
            save(path,dict(job,done=True))
            print(time.ctime(),"received",job["display_name"],len(job["inputs"]),flush=True)
        elif r.state.name in ("JOB_STATE_PENDING","JOB_STATE_QUEUED","JOB_STATE_RUNNING"):
            pending+=job["tokens"]
        else:
            raise RuntimeError(f"Inspect job {job['name']} in {r.state}")
    waiting=[f for f in sorted(store.glob("input-*.json")) if f.stem[6:] not in reserved]
    while waiting and (flush or len(waiting)>=12):
        group=[]
        size=tokens=0
        for f in waiting[:48]:
            d=load(f)
            weight=len(json.dumps(d["prompt"]))+2048
            if size+weight>14_000_000 or pending+tokens+d["tokens"]>3_500_000:
                break
            group.append(f)
            size+=weight
            tokens+=d["tokens"]
        if not group:
            if not pending:
                raise ValueError("Oversized prompt")
            break
        dispatch(client,store,group)
        pending+=tokens
        waiting=waiting[len(group):]
    return not pending and not waiting

def grade(store,key,q,dataset,judge):
    context=load(store/("input-"+key+".json"))
    response=load(store/("answer-"+key+".json"))
    if q.id!=context["query_id"] or digest(store/("input-"+key+".json"))!=response["usage"]["input_sha256"]:
        raise ValueError("Wrong prompt")
    data=response["data"]
    row=QueryResult(query_id=q.id,query=q.query,answer=data["answer"],reasoning=data["reasoning"],
        context=context["context"],context_tokens=count_tokens(context["context"]),
        retrieve_time_ms=context["retrieve_time_ms"],gold_answers=q.gold_answers,correct=False,
        judge_reason="",meta=q.meta,category_axes=dataset.get_result_categories(q.meta))
    if not row.context:
        row.judge_reason="empty context — no memories retrieved"
        if dataset.name=="beam":
            row.score=0.
    elif hasattr(dataset,"score_result"):
        row.score=float(dataset.score_result(row,judge._llm))
        row.correct=row.score>=.5
        row.judge_reason=f"score={row.score:.3f}"
    else:
        fn=dataset.get_judge_prompt_fn(q.meta.get("question_type") or q.meta.get("category"),meta=q.meta) if hasattr(dataset,"get_judge_prompt_fn") else dataset.build_judge_prompt
        verdict=judge.score(q.query,row.answer,q.gold_answers,fn)
        row.correct,row.judge_reason=verdict.correct,verdict.reason
    save(store/("grade-"+key+".json"),asdict(row))

def consume(store,questions,dataset,finished):
    judge=GeminiJudge(GeminiLLM(MODEL))
    opts=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1),timeout=180000)
    with genai.Client(http_options=opts) as client, ThreadPoolExecutor(4) as pool:
        while True:
            flush=finished.is_set()
            idle=tick(client,store,flush)
            ready=[k for k in questions if (store/("answer-"+k+".json")).exists()
                   and not (store/("grade-"+k+".json")).exists()]
            tasks=[pool.submit(grade,store,k,questions[k],dataset,judge) for k in ready]
            for t in tasks:
                t.result()
            if flush and idle:
                return
            if flush:
                time.sleep(60)
            else:
                finished.wait(60)

def run(runner,dataset,split,memory,run_id,logs):
    store=logs/"batch"
    store.mkdir(exist_ok=True)
    path=runner._output_path(dataset.name,split,run_id,"rag")
    qs={q.id:q for q in dataset.load_queries(split)}
    previous={}
    if path.exists():
        old=load(path)
        if old["judge_llm"]!="gemini:"+MODEL or old["run_name"]!=run_id:
            raise ValueError("Wrong run")
        previous=validate(old,{r["query_id"]:vars(qs[r["query_id"]]) for r in old["results"]})
    remaining={sha(k):q for k,q in qs.items() if k not in previous}
    if not {p.stem[6:] for p in store.glob("input-*.json")}<=remaining.keys() and len(previous)!=len(qs):
        raise ValueError("Unexpected staged questions")
    memory._record(dict(stage="batch_start",code=digest(__import__("pathlib").Path(__file__)),
                        prior=len(previous),remaining=len(remaining)))
    groups=collections.defaultdict(list)
    for key,q in remaining.items():
        groups[q.user_id].append((key,q))
    docs=collections.defaultdict(list)
    if groups:
        for d in dataset.load_documents(split,user_ids=set(groups)):
            uid=dataset.get_isolation_id(d)
            if uid in groups:
                if uid!=d.user_id:
                    raise ValueError("Isolation mismatch")
                docs[uid].append(d)
        if groups.keys()!=docs.keys():
            raise ValueError("Missing histories")
    retrieval_slots=threading.BoundedSemaphore(4)
    def prepare(uid):
        memory.ingest(docs[uid])
        for key,q in groups[uid]:
            target=store/("input-"+key+".json")
            if not target.exists():
                with retrieval_slots:
                    stage(dataset,split,q,memory,target)
    order=sorted(groups,key=lambda uid:not (logs/(memory._network(uid)+".complete")).exists())
    finished=threading.Event()
    errors=[]
    with ThreadPoolExecutor(1) as background:
        future=background.submit(consume,store,remaining,dataset,finished)
        try:
            for i in range(0,len(order),64):
                memory.initialize()
                try:
                    with ThreadPoolExecutor(memory.unit_concurrency) as pool:
                        for f in as_completed([pool.submit(prepare,uid) for uid in order[i:i+64]]):
                            try:
                                f.result()
                            except Exception as exc:
                                traceback.print_exc()
                                errors.append(exc)
                            if future.done():
                                future.result()
                finally:
                    memory.cleanup()
        finally:
            finished.set()
        future.result()
    if errors:
        raise errors[0]
    results=[QueryResult(**(previous[k] if k in previous else load(store/("grade-"+sha(k)+".json")))) for k in qs]
    if [r.query_id for r in results]!=list(qs):
        raise ValueError("Incomplete results")
    units=[r for r in map(json.loads,(logs/"usage.jsonl").read_text().splitlines()) if r["stage"]=="unit_complete"]
    correct=sum(r.correct for r in results)
    score=sum(r.score if r.score is not None else int(r.correct) for r in results)/len(qs)
    summary=EvalSummary(dataset=dataset.name,split=split,category=None,memory_provider=memory.name,
        run_name=run_id,mode="rag",oracle=False,total_queries=len(qs),correct=correct,
        accuracy=score,ingestion_time_ms=sum(r["seconds"] for r in units)*1000,
        ingested_docs=sum(len(v) for v in docs.values())+int(old["ingested_docs"] if previous else 0),
        score_type=dataset.score_type,answer_llm=ANSWER,judge_llm="gemini:"+MODEL,results=results)
    runner._dataset_metrics=dataset.summary_metrics(results) or {}
    runner._save(summary,query_ids=set(qs))
    return summary

