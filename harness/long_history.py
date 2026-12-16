"""Long histories only. Resume a verified chronological prefix and failed API checkpoint."""
import datetime,hashlib,json,time
from settlement import SettlingProvider
from batch_track import save
from regrade import load

def fingerprint(description,docs):
    h=hashlib.sha256(description.encode())
    for d in docs:
        h.update(json.dumps([d.id,d.content,d.timestamp,d.messages]).encode())
    return h.hexdigest()

class LongProvider(SettlingProvider):
    def _assistant(self,messages):
        state=self.local
        if state.skip:
            state.skip-=1
            # The prefix is already in Postgres. Do not repeat model or MCP calls.
            return [],{}
        if state.prefix is not None:
            prior=state.prefix
            if messages!=[m for m in prior if m.get("type") not in ("function_call","function_call_output")]:
                raise ValueError("Checkpoint conversation differs")
            messages[:]=prior
            state.prefix=None
        try:
            reply,usage=super()._assistant(messages)
        except Exception:
            # The failed call made no local writes. At this point all previous
            # remember calls have returned and their source links were saved.
            state.failed=dict(messages=messages,completed=state.completed,usage=state.usage)
            raise
        for field,n in usage.items():
            state.usage[field]=state.usage.get(field,0)+n
        state.completed+=1
        return reply,usage

    def _record(self,row):
        if row["stage"]=="capture":
            s=self.local
            if s.skip or s.prefix is not None or s.completed!=row["calls"]:
                raise ValueError("Capture checkpoint mismatch")
            row.update(s.usage)
            row["notes"]+=s.prior_notes
            row["next_wiki"]=s.deadline
        super()._record(row)

    def _session(self,unit,doc,restart,deadline):
        s=self.local
        s.deadline=deadline
        s.skip=s.completed=restart.get("completed",0)
        s.prefix=restart.get("messages")
        s.usage=dict(restart.get("usage",{}))
        s.prior_notes=restart.get("notes",0)
        s.failed=None
        self._ingest_session(unit,doc)

    def _ingest_unit(self,unit,docs):
        start=time.monotonic()
        docs.sort(key=lambda d:d.timestamp or "")
        key=fingerprint(self.description,docs)
        if self._complete(unit,key):
            return
        path=self.logs/(unit.network+".interrupted.json")
        history=self.attempts.get(unit.network,[])
        caps=[r for r in history if r["stage"]=="capture"]
        pos=len(caps)
        if history:
            if history[0].get("key")!=key or [r["doc"] for r in caps]!=[d.id for d in docs[:pos]]:
                raise ValueError("Changed history")
            if any(r["stage"]=="unit_complete" for r in history):
                raise ValueError("Missing completed history marker")
        checkpoint=load(path) if path.exists() else {}
        if checkpoint and checkpoint["key"]!=key:
            raise ValueError("Changed checkpoint")
        if checkpoint and checkpoint["position"]<pos:
            checkpoint={}
        counts=self._state(unit)
        notes=sum(r["notes"] for r in caps)
        turns=sum(r["turns"] for r in caps)
        if checkpoint:
            if checkpoint["state"]!=counts or checkpoint["position"]!=pos or counts[:2]!=[
                notes+checkpoint["notes"],turns+len(docs[pos].messages or self._turns(docs[pos].content))]:
                raise ValueError("Partial session has changed")
        elif counts[:2]!=[notes,turns] or (not history and counts!=[0,0,0,0]):
            raise ValueError("Unverified partial state. Inspection required.")
        if history:
            self._record(dict(network=unit.network,stage="resume_prefix",sessions=pos,
                              checkpoints=checkpoint.get("completed",0)))
        else:
            self._record(dict(network=unit.network,stage="start",key=key,sessions=len(docs)))
        deadline=checkpoint.get("next_wiki") if checkpoint else caps[-1]["next_wiki"] if caps else None
        next_wiki=[datetime.datetime.fromisoformat(deadline) if deadline else None]
        for i in range(pos,len(docs)):
            doc=docs[i]
            if not checkpoint and doc.timestamp:
                self._supervise(unit,datetime.datetime.fromisoformat(doc.timestamp),next_wiki)
            deadline=next_wiki[0].isoformat() if next_wiki[0] else None
            try:
                self._session(unit,doc,checkpoint,deadline)
            except Exception:
                if self.local.failed is not None:
                    state=self._state(unit)
                    prior=self._sql("SELECT count(*) FROM episodes WHERE network_id=%s AND conversation_id=%s",
                        (unit.network,hashlib.sha256(doc.id.encode()).hexdigest()[:32]))[0][0]
                    save(path,dict(self.local.failed,key=key,position=i,notes=prior,
                                   state=state,next_wiki=deadline))
                raise
            checkpoint={}
        self._settle(unit)
        prior=history[-1]["wall_time"]-history[0]["wall_time"] if history else 0
        self._record(dict(network=unit.network,stage="unit_complete",dream=True,key=key,
                          seconds=prior+time.monotonic()-start,state=self._state(unit)))

