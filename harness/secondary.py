"""Secondary blind LoCoMo regrade. Neither reader nor any stored answer is changed."""
import fcntl, hashlib, json, os, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from regrade import ROOT, AMB, OUT, load, rows, validate, digest, SOURCES

MODEL="gpt-4o-mini-2024-07-18"
DEST=OUT/"locomo-secondary.json"
INPUT=OUT/"locomo-answers.json.gz"
REF=AMB/"outputs"/(SOURCES["locomo-hindsight"]+".json.gz")
QUESTIONS=AMB/"data/locomo/locomo10/queries.json.gz"
def key(text):
    return hashlib.sha256(text.encode()).hexdigest()
def sources():
    q=rows(load(QUESTIONS),"id")
    h=validate(load(REF),q)
    a=rows(load(INPUT))
    if not a.keys()==q.keys() or len(q)!=1540:
        raise ValueError("Incomplete LoCoMo results")
    return q,{"ayestar":a,"hindsight":h}

def score(prompt):
    schema=dict(type="object",properties=dict(reason=dict(type="string"),correct=dict(type="boolean")),
                required=["reason","correct"],additionalProperties=False)
    payload=dict(model=MODEL,temperature=0,max_tokens=200,messages=[dict(role="user",content=prompt)],
        response_format=dict(type="json_schema",json_schema=dict(name="verdict",strict=True,schema=schema)))
    req=urllib.request.Request("https://api.openai.com/v1/chat/completions",json.dumps(payload).encode(),
        {"Authorization":"Bearer "+os.environ["OPENAI_API_KEY"],"Content-Type":"application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req,timeout=90) as r:
                data=json.load(r)
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429,500,502,503,504) or attempt==4:
                raise
            time.sleep(5*2**attempt)
    u=data["usage"]
    result=data["choices"][0]
    if data["model"]!=MODEL or result["finish_reason"]!="stop" or result["message"].get("refusal"):
        raise ValueError("Missing verdict")
    v=json.loads(result["message"]["content"])
    if type(v["correct"]) is not bool:
        raise ValueError("Invalid verdict")
    return dict(v,model=MODEL,prompt_hash=key(prompt),input=u["prompt_tokens"],
                cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens",0),output=u["completion_tokens"])

def dollars(v):
    return (.15*v["input"]-.075*v["cached"]+.60*v["output"])/1e6

def manifest():
    return dict(model=MODEL,questions=digest(QUESTIONS),ayestar=digest(INPUT),hindsight=digest(REF),
                code=digest(ROOT/"secondary.py"),template=digest(AMB/"src/memory_bench/dataset/locomo.py"))

def jobs():
    from memory_bench.dataset import get_dataset
    ds=get_dataset("locomo")
    q,systems=sources()
    prompts={}
    pairs={k:{} for k in systems}
    for name,answers in systems.items():
        for qid,r in answers.items():
            p=ds.build_judge_prompt(q[qid]["query"],q[qid]["gold_answers"],r["answer"])
            prompts[key(p)]=p
            pairs[name][qid]=key(p)
    return pairs,prompts

def run():
    if DEST.exists():
        return
    folder=ROOT/"private/secondary"
    folder.mkdir(exist_ok=True)
    pairs,prompts=jobs()
    conf=manifest()
    def one(k):
        path=folder/(k+".json")
        if not path.exists():
            v=score(prompts[k])
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(v))
            tmp.replace(path)
        v=load(path)
        if v["model"]!=MODEL or v["prompt_hash"]!=k:
            raise ValueError("Stale checkpoint")
        return k,v
    verdicts={}
    ordered=sorted(prompts)
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(ordered),48):
            verdicts.update(pool.map(one,ordered[i:i+48]))
            spend=sum(map(dollars,verdicts.values()))
            print(time.ctime(),len(verdicts),len(ordered),round(spend,5),flush=True)
            if spend>.9:
                raise ValueError("Estimated budget stop")
    tmp=DEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(pairs=pairs,verdicts=verdicts,configuration=conf)))
    tmp.replace(DEST)

def verify():
    data=load(DEST)
    if data["configuration"]!=manifest():
        raise ValueError("Source changed")
    q,systems=sources()
    pairs=data["pairs"]
    v=data["verdicts"]
    if pairs.keys()!=systems.keys() or any(s.keys()!=q.keys() for s in pairs.values()):
        raise ValueError("Coverage mismatch")
    if {k for s in pairs.values() for k in s.values()}!=v.keys():
        raise ValueError("Verdict coverage mismatch")
    if any(r["prompt_hash"]!=k or r["model"]!=MODEL or type(r["correct"]) is not bool for k,r in v.items()):
        raise ValueError("Malformed grade")
    if "--prompts" in sys.argv and pairs!=jobs()[0]:
        raise ValueError("Prompt mismatch")
    grades={name:{k:v[h]["correct"] for k,h in s.items()} for name,s in pairs.items()}
    print("Secondary",MODEL,{name:sum(s.values()) for name,s in grades.items()},len(q),"prompts",len(v),
          "cost USD",round(sum(map(dollars,v.values())),5))
    return grades
if __name__=="__main__":
    if "--run" in sys.argv:
        with (ROOT/"private/secondary.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    verify()

