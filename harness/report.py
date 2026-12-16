"""Derive tables and anonymized usage ledgers only from complete cohorts."""
import hashlib, json, re, statistics, math, gzip, collections
from regrade import AMB,ROOT,OUT,MODEL,SOURCES,rows,validate,load,digest
from evaluate import SPLITS

def jsonlines(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l]

def interval(k,n):
    z=1.959964
    p=k/n
    delta=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return tuple((p+z*z/(2*n)+d)/(1+z*z/n) for d in (-delta,delta))

def cost(logs,name,n):
    records=jsonlines(logs/"usage.jsonl")
    start=next(i for i,r in enumerate(records) if r["stage"]=="run_start" and r["name"]==name)
    end=next(r for r in records[start:] if r["stage"]=="run_end")
    # A completed pilot is included in the full LongMemEval run.
    records=records[:records.index(end)+1]
    cap=[r for r in records if r["stage"]=="capture"]
    dream=[r for r in records if "exit" in r]
    units=[r for r in records if r["stage"]=="unit_complete"]
    if len(units)!=n or any(r["state"][-1] and not r.get("deferred") for r in units):
        raise ValueError("Missing or unsettled histories")
    capture=sum(.1*r["input_tokens"]-.09*r["cached_tokens"]+.025*r["cache_writes"]+.5*r["output_tokens"] for r in cap)/1e6
    if any(r.get("cost_usd") is None for r in dream):
        raise ValueError("Missing dreamer usage")
    dreams=sum(r["cost_usd"] for r in dream)
    gemini=[r for r in jsonlines(logs/"gemini.jsonl") if r["time"]<=end["wall_time"]]
    batches={p.stem[7:]:load(p)["usage"] for p in (logs/"batch").glob("answer-*.json")
             if name!="pilot"}
    gemini.extend(batches.values())
    charges=collections.Counter()
    for r in gemini:
        p,c=r["prompt"],r["cached"]
        a,b=(.25,1.5) if r["model"]=="gemini:"+MODEL else ((2,12) if p<=200000 else (4,18))
        if r.get("route")=="batch":
            a,b=a/2,b/2
        charges[r["model"]]+=(a*(p-.9*c)+b*(r["total"]-p))/1e6
    embeds=[]
    for unit in units:
        content=(logs/(unit["network"]+".servers.log")).read_text()
        embeds.extend(map(int,re.findall(r"AMB_EMBED text-embedding-3-small (\d+)",content)))
    if not embeds or min(embeds)<=0:
        raise ValueError("Missing embedding usage")
    memory=capture+dreams+.02*sum(embeds)/1e6
    summary=dict(blocked_sessions=sum(bool(r.get("blocked")) for r in cap),
        failed_dreams=sum(bool(r.get("exit")) for r in dream),
        deferred={r["network"]:r["state"][-1] for r in units if r.get("deferred")},histories=n, sessions=len(cap), notes=sum(r["notes"] for r in cap),
        calls=sum(r["calls"] for r in cap), capture=capture,dreams=dreams,embeddings=.02*sum(embeds)/1e6,
        batch_answers=len(batches),gemini=dict(charges),memory_per_history=memory/n,all_per_history=(memory+sum(charges.values()))/n,
        elapsed_seconds=end["wall_time"]-records[0]["wall_time"],
        mean_ingest_seconds=statistics.mean(r["seconds"] for r in units),
        no_tool_runs=sum(not r["tool_seen"] for r in dream),embedding_tokens=sum(embeds),raw=end["raw"])
    (OUT/(name+"-cost.json")).write_text(json.dumps(summary,indent=2))
    with gzip.open(OUT/(name+"-usage.json.gz"),"wt") as f:
        json.dump(dict(usage=[{k:v for k,v in r.items() if k not in ("stderr","cost_error","doc")} for r in records],
            gemini=gemini,embeddings=embeds),f)
    return summary
