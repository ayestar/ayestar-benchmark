"""One native hybrid recall. No extra lookups, model calls, or gold-derived features."""
import json,re
from memory_bench.memory.ayestar import AyestarMemoryProvider,_mcp_call
from memory_bench.models import Document
from memory_bench.utils import count_tokens

BUDGET=40960
LIMIT=1024
STOP=set("""the a an and or but for from in on to by of at after before between with about into over under
it its is am are be been was were did do does has have had having will would should can could may might
that this these those when which who what where why how whom whose there they their them us we our my you
your his her him she his he i me myself as so if than then not all any some most many much more less
tell give please remember recall remind know chat conversation previous mentioned said say time""".split())

def keywords(query):
    words=re.findall(r"[^\W_]+",query.casefold())
    return list(dict.fromkeys(w for w in words if w not in STOP and len(w)>1))[:24]

def blocks(hits,budget=BUDGET):
    """Keep native rank for selection. Combine related evidence under one dated header."""
    remaining=budget
    groups={}
    def put(group,header,order,line):
        nonlocal remaining
        if group in groups and order in groups[group][1]:
            return
        cost=count_tokens(line)+3
        if group not in groups:
            cost+=count_tokens(header)+12
        if cost<=remaining:
            groups.setdefault(group,(header,{}))[1][order]=line
            remaining-=cost
    def index(mid):
        return int(mid[1:]) if re.fullmatch(r"t\d+",mid) else 10**9
    for i,r in enumerate(hits):
        if remaining<12:
            break
        if r["type"]=="wiki_section":
            put(("wiki",r["wiki_id"]),f'Wiki summary | {r["wiki_title"]}',
                (i,0),f'{r.get("label","")}: {r["content"]}')
            continue
        cid=("conversation",r.get("conversation_id") or r["id"])
        header=f'Conversation | {r.get("recorded_at","undated")}'
        src=r.get("source")
        if src:
            for t in [src]+list(reversed(src.get("before",[])))+src.get("after",[]):
                mid=t["message_id"]
                put(cid,header,(index(mid),0,mid),f'{mid} {t["role"]}: {t["content"]}')
        anchor=r.get("captured_after","")
        put(cid,header,(index(anchor),1,i),f'Note after {anchor}: {r["content"]}')
    docs=[]
    for header,items in groups.values():
        content="\n".join([header]+[items[k] for k in sorted(items)])
        docs.append(Document(id=str(len(docs)),content=content))
    rendered="\n\n".join(f"## Memory {i+1}\n{doc.content}" for i,doc in enumerate(docs))
    if count_tokens(rendered)>budget:
        raise ValueError("Context budget exceeded")
    return docs

class Hybrid(AyestarMemoryProvider):
    def ingest(self,*args,**kwargs):
        raise RuntimeError("Retrieval-only comparison")
    def retrieve(self,query,k=10,user_id=None,query_timestamp=None):
        with self._unit(user_id) as unit:
            result=_mcp_call(unit.s1,"recall",dict(query=query,keywords=keywords(query),limit=LIMIT))
        return blocks(result["results"]),None

