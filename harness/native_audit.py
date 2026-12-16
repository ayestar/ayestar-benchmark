"""Offline audit of native one-recall runs. No provider calls or DB reads."""
import csv, collections, datetime, gzip, hashlib, json, math, re, statistics, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
AMB=ROOT/"private/amb"
def need(condition,why):
    if not condition:
        raise ValueError(why)
def load(p):
    with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:
        return json.load(f)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def indexed(rs,field="query_id"):
    a={r[field]:r for r in rs}
    need(len(a)==len(rs) and a,"missing or duplicate IDs")
    return a
def csvout(name,data):
    with (ROOT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)
def date(s):
    # Pinned loader drops the parenthesized weekday and any following clock.
    s=s.split("(")[0].strip()
    for fmt in ("%Y/%m/%d %H:%M","%Y-%m-%d %H:%M:%S","%Y-%m-%d","%Y/%m/%d"):
        try:
            return datetime.datetime.strptime(s,fmt).isoformat()+"Z"
        except ValueError:
            pass
    raise ValueError("Unrecognized date")
def inputs():
    path=ROOT/"private/hybrid-lme/batch"
    if not path.is_dir():
        path=ROOT/"inputs"
    return path
def analyze(r,context):
    # A hit requires an unambiguous source turn, never text inside a note or wiki.
    ids=r["haystack_session_ids"]
    sessions=r["haystack_sessions"]
    dates=r["haystack_dates"]
    need(len(ids)==len(sessions)==len(dates),"alignment")
    gold=set(r["answer_session_ids"])
    need(len(gold)==len(r["answer_session_ids"]) and all(ids.count(s)==1 for s in gold),"invalid source sessions")
    unique=collections.Counter((t["role"],t["content"]) for session in sessions for t in session)
    groups=collections.defaultdict(list)
    for block in re.split(r"(?m)^## Memory [0-9]+\n",context):
        if block.startswith("Conversation | "):
            header,_,body=block.partition("\n")
            groups[header[15:]].append("\n"+body+"\n")
    found=set()
    oldest=min(date(s) for i,s in zip(ids,dates) if i in gold)
    age=(datetime.date.fromisoformat(date(r["question_date"])[:10])-datetime.date.fromisoformat(oldest[:10])).days
    oldest_hit=oldest_marked=False
    represented=set()
    labeled=matched=0
    fullturns=kept=0
    for sid,session,when in zip(ids,sessions,dates):
        blocks=groups[date(when)]
        for i,t in enumerate(session):
            key=(t["role"],t["content"])
            fullturns+=1
            flag=bool(t.get("has_answer"))
            labeled+=flag
            if unique[key]!=1 or not key[1].strip():
                continue
            row=f"\nt{i} {key[0]}: {key[1]}\n"
            if any(row in b for b in blocks):
                kept+=1
                represented.add(sid)
                if sid in gold and date(when)==oldest:
                    oldest_hit=True
                    oldest_marked|=flag
                if sid in gold:
                    found.add(sid)
                matched+=flag
    need(labeled or r['question_id'].endswith('_abs'),"answerable question has no marked turn")
    return dict(oldest_age_days=age,oldest_hit=oldest_hit,oldest_marked=oldest_marked,
        history_sessions=len(set(ids)),represented_sessions=len(represented),gold_sessions=len(gold),matched_sessions=len(found),marked_turns=labeled,
        matched_marked_turns=matched,all_turns=fullturns,unique_turn_matches=kept)
def evidence():
    dataset=AMB/".datasets/longmemeval/longmemeval_s_cleaned.json"
    need(sha(dataset.read_bytes())==load(OUT/"tracka2-lme.json")["data"],"unrecognized dataset")
    data=indexed(load(dataset),"question_id")
    src=load(OUT/"hybrid-ayestar-lme.json")
    a=indexed(src["results"])
    u=indexed(src["usage"],"key")
    need(a.keys()==data.keys() and len(a)==len(u)==500,"coverage")
    audit=[]
    for k in sorted(a):
        h=sha(k.encode())
        f=inputs()/("input-"+h+".json")
        b=f.read_bytes()
        need(sha(b)==u[h]["input_sha256"],"input differs from receipt "+k)
        p=json.loads(b)
        need(p["query_id"]==k and p["context"] in p["prompt"] and data[k]["question"] in p["prompt"],"reader mismatch")
        need(p["retrieve_time_ms"]==a[k]["retrieve_time_ms"],"time mismatch")
        row=analyze(data[k],p["context"])
        audit.append(dict(question_id=k,category=data[k]["question_type"],abstention=k.endswith("_abs"),
            **row,correct=a[k]["correct"],deferred=a[k]["deferred"],receipt=sha(b)))
    csvout("SOURCE_MATCHES.csv",audit)
    return audit
def coverage(g):
    n=len(g)
    tot=lambda k:sum(x[k] for x in g)
    anyhit=sum(x["matched_sessions"]>0 for x in g)
    every=sum(x["matched_sessions"]==x["gold_sessions"] for x in g)
    marked=sum(x["matched_marked_turns"]>0 for x in g)
    return [n,anyhit,every,marked,tot("matched_sessions"),tot("gold_sessions"),tot("matched_marked_turns"),tot("marked_turns"),tot("correct")]
def perf():
    rows=[]
    for split,name in (("locomo","LoCoMo"),("lme","LongMemEval-S standard"),("hybrid","LongMemEval-S native hybrid"),("1m","BEAM 1M")):
        raw=load(OUT/"hybrid-ayestar-lme.json")["results"] if split=="hybrid" else load(OUT/(split+"-answers.json.gz"))
        t=sorted(r["retrieve_time_ms"] for r in raw)
        n=len(t)
        need(n=={"locomo":1540,"lme":500,"hybrid":500,"1m":700}[split] and len(indexed(raw))==n and t[0]>0,"invalid times")
        rows.append(dict(run=name,questions=n,median_ms=round(statistics.median(t),2),p95_ms=t[math.ceil(.95*n)-1],
                         mean_ms=round(statistics.mean(t),2),under_1s=sum(x<1000 for x in t),mean_context=round(statistics.mean(r["context_tokens"] for r in raw))))
    csvout("RECALL_TIMING.csv",rows)
    return rows
def locomo():
    raw=indexed(load(OUT/"locomo-answers.json.gz"))
    data=load(OUT/"locomo-secondary.json")
    pairs=data["pairs"]["ayestar"]
    qs=indexed(load(AMB/"data/locomo/locomo10/queries.json.gz"),"id")
    need(len(raw)==1540 and qs.keys()==pairs.keys()==raw.keys(),"LoCoMo coverage")
    labels={"single-hop":"Multi-hop (1)","temporal":"Temporal (2)","multi-hop":"Open-domain (3)","open-domain":"Single-hop (4)"}
    groups=collections.defaultdict(list)
    for k,r in raw.items():
        q=qs[k]["meta"]
        for g in ("All",labels[q["category"]],q["sample_id"]):
            groups[g].append(k)
    out=[]
    for g,ids in sorted(groups.items()):
        first=[raw[k]["correct"] for k in ids]
        second=[data["verdicts"][pairs[k]]["correct"] for k in ids]
        out.append(dict(group=g,n=len(ids),primary=sum(first),secondary=sum(second),
                        both=sum(x and y for x,y in zip(first,second))))
    csvout("LOCOMO_SCORES.csv",out)
    return out
if __name__=="__main__":
    a=evidence()
    answerable=[x for x in a if not x["abstention"]]
    need(len(answerable)==470,"abstention count")
    print("n any all marked session_hits total flagged_hits total correct")
    for name in ["All answerable",*sorted({x["category"] for x in a})]:
        g=[x for x in answerable if name=="All answerable" or x["category"]==name]
        print(name,coverage(g))
    print("Abstention",sum(r["correct"] for r in a if r["abstention"]),len(a)-len(answerable))
    print("All turns, matched unique turns",sum(x["all_turns"] for x in answerable),sum(x["unique_turn_matches"] for x in answerable))
    print("Deferred",[(x["matched_sessions"],x["gold_sessions"],x["matched_marked_turns"]) for x in answerable if x["deferred"]])
    for threshold in [0,7,30,90,180]:
        group=[r for r in answerable if r["oldest_age_days"]>=threshold]
        print("Oldest source >=",threshold,len(group),*[sum(t[k] for t in group) for k in ("oldest_hit","oldest_marked","correct")])
    print("Source sessions matched / indexed",sum(x["represented_sessions"] for x in answerable),sum(x["history_sessions"] for x in answerable))
    print(perf())
    print(locomo())

