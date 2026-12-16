"""Resume BEAM at the exact rubric item, including votes from before this feature."""
import collections,math,re,threading
from regrade import ROOT,AMB,MODEL,OUT,load,rows
from batch_track import sha,save

def criteria(q):
    items=list(q["meta"].get("rubric") or [])
    if q["meta"]["question_category"]=="event_ordering":
        items=[i if "should" in str(i).lower() else f"LLM response should mention: {i}" for i in items]
    if not items and q["gold_answers"]:
        items=[f'LLM response should contain: {q["gold_answers"][0]}']
    return items

def import_receipts(split):
    store=ROOT/"private"/("tracka2-"+split)/"batch"
    folder=store.parent/"votes"
    if folder.exists():
        raise ValueError("Receipts already imported")
    qs=rows(load(AMB/"data/beam"/split/"queries.json.gz"),"id")
    old=collections.defaultdict(list)
    for line in (ROOT/"private"/(split+".log")).read_text().splitlines():
        m=re.search(r"\[([^\]]+)\] rubric item score=(\d\.\d) for: (.*)",line)
        if not m:
            continue
        k=m[1]
        item=criteria(qs[k])[len(old[k])]
        if item[:80].splitlines()[0]!=m[3] or float(m[2]) not in (0,.5,1):
            raise ValueError("Unmatched AMB item")
        old[k].append(dict(criterion=sha(item),score=float(m[2]),source="amb_log"))
    records=[]
    partial=0
    for k,items in old.items():
        answer=load(store/("answer-"+sha(k)+".json"))["data"]["answer"]
        grade=store/("grade-"+sha(k)+".json")
        if grade.exists():
            g=load(grade)
            if g["answer"]!=answer or g["query_id"]!=k or len(items)!=len(criteria(qs[k])) or not math.isclose(g["score"],sum(x["score"] for x in items)/len(items)):
                raise ValueError("Failed to reconstruct AMB grade")
        else:
            partial+=len(items)
        records.append(dict(query_id=k,answer_sha=sha(answer),judge=MODEL,items=items))
    if (len(records),partial,sum(len(r["items"]) for r in records))!=(148,8,483):
        raise ValueError("Unexpected receipt count")
    temp=store.parent/"votes.import"
    temp.mkdir()
    for r in records:
        save(temp/(sha(r["query_id"])+".json"),r)
    temp.rename(folder)
    print("Imported",len(records),"questions including",partial,"partial item scores")

def install(dataset,logs):
    folder=logs/"votes"
    folder.mkdir(exist_ok=True)
    original=dataset.score_result
    evaluate=dataset._rubric_item_score
    local=threading.local()
    def score(result,llm):
        key=result.query_id
        path=folder/(sha(key)+".json")
        data=dict(query_id=key,answer_sha=sha(result.answer),judge=MODEL)
        if llm.model_id!="gemini:"+MODEL:
            raise ValueError("Judge changed")
        saved=load(path) if path.exists() else dict(data,items=[])
        if any(saved[k]!=v for k,v in data.items()):
            raise ValueError("Receipt does not match answer")
        local.path,local.data,local.position=path,saved,0
        total=original(result,llm)
        if local.position!=len(saved["items"]) or not local.position:
            raise ValueError("Changed rubric")
        return total
    def vote(query,answer,criterion,llm):
        i=local.position
        items=local.data["items"]
        if i<len(items):
            if items[i]["criterion"]!=sha(criterion) or items[i]["score"] not in (0,.5,1):
                raise ValueError("Invalid saved criterion")
            value=items[i]["score"]
        else:
            value=evaluate(query,answer,criterion,llm)
            items.append(dict(criterion=sha(criterion),score=value,source="direct"))
            save(local.path,local.data)
        local.position+=1
        return value
    dataset.score_result=score
    dataset._rubric_item_score=vote

def publish(split):
    folder=ROOT/"private"/("tracka2-"+split)/"votes"
    qs=rows(load(AMB/"data/beam"/split/"queries.json.gz"),"id")
    data=rows(load(OUT/(split+"-answers.json.gz")))
    if data.keys()!=qs.keys():
        raise ValueError("Incomplete split")
    votes=[]
    for k,row in data.items():
        if not row["context_tokens"]:
            if row["score"]!=0:raise ValueError("Empty context")
            continue
        v=load(folder/(sha(k)+".json"))
        values=[i["score"] for i in v["items"]]
        if (v["query_id"]!=k or v["answer_sha"]!=sha(row["answer"]) or v["judge"]!=MODEL or
            [i["criterion"] for i in v["items"]]!=[sha(i) for i in criteria(qs[k])] or
            not math.isclose(sum(values)/len(values),row["score"])):
            raise ValueError("Invalid vote ledger")
        votes.append(v)
    save(OUT/(split+"-votes.json"),votes)

