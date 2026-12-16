"""One native search of named-speaker conversations. No access to QA metadata."""
import json
from collections import defaultdict
from hybrid import keywords
from memory_bench.memory.ayestar import _mcp_call
from memory_bench.models import Document
from memory_bench.utils import count_tokens
from settlement import SettlingProvider

LIMIT=1024
BUDGET=15360

def dialogue(value):
    t=json.loads(value)
    return t["speaker"]+": "+t["text"]+(" [image caption: "+t["blip_caption"]+"]" if t.get("blip_caption") else "")

def render(hits,budget=BUDGET):
    # Deduplicate source turns. Use native relevance for selection and time for display.
    groups=defaultdict(dict)
    notes=[]
    seen=set()
    for rank,h in enumerate(hits):
        date=h.get("recorded_at","undated")[:10]
        if h["type"]=="wiki_section":
            note=f'Wiki | {h["wiki_title"]} | {h.get("label","")} | {h["content"]}'
        else:
            note=f'Note | {date} | {h["content"]}'
            s=h.get("source")
            if s:
                cid=h["conversation_id"]
                for t in [s]+s.get("before",[])+s.get("after",[]):
                    idx=int(t["message_id"].removeprefix("t"))
                    groups[(date,cid)].setdefault(idx,(rank,dialogue(t["content"])))
        if note not in seen:
            notes.append(note)
            seen.add(note)
    remaining=budget-32
    def take(line):
        nonlocal remaining
        n=count_tokens(line)+2
        if n>remaining:
            return False
        remaining-=n
        return True
    # Reserve space for the highest-ranked wiki and episode evidence.
    selected=[]
    for note in notes[:36]:
        if remaining<budget*.78:
            break
        if take(note):
            selected.append(note)
    chosen=defaultdict(dict)
    turns=sorted((rank,g,i,line) for g,items in groups.items() for i,(rank,line) in items.items())
    for rank,g,i,line in turns:
        if g not in chosen and not take("Conversation | "+g[0]):
            continue
        if take(line):
            chosen[g][i]=line
    for note in notes:
        if remaining<12:
            break
        if note not in selected and take(note):
            selected.append(note)
    lines=[]
    for g,items in sorted(chosen.items()):
        lines.append("Conversation | "+g[0])
        lines.extend(items[i] for i in sorted(items))
    lines.extend(selected)
    if not lines:
        return []
    content="\n".join(lines)
    if count_tokens("## Memory 1\n"+content)>budget:
        raise ValueError("Exceeded named-dialogue budget")
    return [Document(id="0",content=content)]

class NamedDialogue(SettlingProvider):
    def __init__(self):
        super().__init__()
        self.description+=f" named dialogue v1 limit={LIMIT} budget={BUDGET}"

    @staticmethod
    def _turns(content):
        result=[]
        for t in json.loads(content):
            if not isinstance(t.get("speaker"),str) or not isinstance(t.get("text"),str):
                raise ValueError("Expected named-speaker dialogue")
            msg={k:t[k] for k in ("speaker","text","blip_caption") if k in t}
            result.append(dict(role="user",speaker=t["speaker"],content=json.dumps(msg,ensure_ascii=False)))
        return result

    def retrieve(self,query,k=10,user_id=None,query_timestamp=None):
        with self._unit(user_id) as unit:
            response=_mcp_call(unit.s1,"recall",dict(query=query,keywords=keywords(query),limit=LIMIT))
        return render(response.get("results") or []),None

