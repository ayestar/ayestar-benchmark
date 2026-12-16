"""Recover a fully captured history and respect product claim expiration."""
import json
import time
import hashlib
import threading
from memory_bench.memory.ayestar import AyestarMemoryProvider

class SettlingProvider(AyestarMemoryProvider):
    def _ingest_session(self,unit,doc):
        self.local.network=unit.network
        self.local.blocked=False
        super()._ingest_session(unit,doc)

    def _assistant(self,messages):
        if self.local.blocked:
            return [],{}
        try:
            return super()._assistant(messages)
        except RuntimeError as exc:
            if "capture agent: 400" not in str(exc) or "Request blocked" not in str(exc):
                raise
            self.local.blocked=True
            self._record(dict(network=self.local.network,stage="blocked_capture"))
            return [],{}

    def _run_dreamer(self,unit,assignment,kind):
        self.local.last=None
        try:
            return super()._run_dreamer(unit,assignment,kind)
        except RuntimeError as exc:
            row=self.local.last
            if (str(exc)!="Invalid dreamer run" or not row or row.get("exit")!=1
                or any(not t.startswith("system2_") for t in row.get("tools",[]))):
                raise
            # A failed wake is charged and recorded. Allow the normal bounded retry.
            return False

    def _complete(self, unit, key):
        marker=self.logs/(unit.network+".complete")
        if marker.exists():
            record=json.loads(marker.read_text())
            if record["state"][-1] and record.get("deferred"):
                if record["key"]!=key or record["state"]!=self._state(unit):
                    raise ValueError("Changed deferred history")
                return True
        return super()._complete(unit,key)

    def _record(self,row):
        if "exit" in row:
            self.local.last=row
        if row["stage"]=="capture" and self.local.blocked:
            row["blocked"]=True
        if row["stage"]=="unit_complete" and row["state"][-1]:
            if row["network"] not in self.deferred:
                raise RuntimeError("Unexpected unfinished work")
            row["deferred"]=True
        if row["stage"]=="episode_reconciliation":
            self.recent.setdefault(row["network"],[]).append(
                bool(row.get("exit")==0 and "system2_release_episodes" in row.get("tools",[])))
        super()._record(row)

    def _settle(self, unit):
        # The native list_pending_episodes tool omits unexpired claims. Never
        # clear a claim, mark an episode complete, or answer with active claims.
        for attempt in range(6):
            try:
                return super()._settle(unit)
            except RuntimeError as exc:
                if "pending after dreaming" not in str(exc):
                    raise
            remaining=self._sql("""SELECT coalesce(max(extract(epoch FROM (claim_expires_at-now()))),0)
                FROM pending_episodes WHERE network_id=%s""",(unit.network,))[0][0]
            if attempt==5:
                # A native explicit release requests more evidence. The dataset is exhausted.
                if remaining>0 or self.recent.get(unit.network,[])[-2:]!=[True,True]:
                    raise RuntimeError("Unresolved pending work at final settlement")
                left=self._pending(unit)[0]
                self.deferred.add(unit.network)
                self._record(dict(network=unit.network,stage="deferred",pending_left=left))
                if self._wikis(unit):
                    self._dreamer(unit,"Maintain existing wikis.","wiki_maintenance")
                return
            wait=max(15,float(remaining)+1)
            self._record(dict(network=unit.network,stage="settlement_wait",seconds=wait))
            time.sleep(wait)

    def initialize(self):
        self.local=threading.local()
        self.attempts={}
        self.recent={}
        self.deferred=set()
        file=self.logs/"usage.jsonl"
        if file.exists():
            with file.open() as f:
                for line in f:
                    r=json.loads(line)
                    net=r.get("network")
                    if r["stage"]=="start":
                        self.attempts[net]=[]
                    if net in self.attempts:
                        self.attempts[net].append(r)
        super().initialize()

    def _ingest_unit(self,unit,docs):
        attempts=self.attempts.get(unit.network,[])
        if not attempts or any(i["stage"]=="unit_complete" for i in attempts):
            return super()._ingest_unit(unit,docs)
        docs.sort(key=lambda d:d.timestamp or "")
        captures=[r for r in attempts if r["stage"]=="capture"]
        if len(captures)!=len(docs):
            return super()._ingest_unit(unit,docs)
        h=hashlib.sha256(self.description.encode())
        for doc in docs:
            h.update(json.dumps([doc.id,doc.content,doc.timestamp,doc.messages]).encode())
        if h.hexdigest()!=attempts[0]["key"] or [d.id for d in docs]!=[r["doc"] for r in captures]:
            raise ValueError("Changed documents in recovery")
        counts=self._state(unit)
        if counts[:2]!=[sum(r["notes"] for r in captures),sum(r["turns"] for r in captures)]:
            raise ValueError("Incomplete capture in database")
        start=time.monotonic()
        self._record(dict(network=unit.network,stage="resume_after_capture",pending=counts[-1]))
        self._settle(unit)
        seconds=attempts[-1]["wall_time"]-attempts[0]["wall_time"]+time.monotonic()-start
        self._record(dict(network=unit.network,stage="unit_complete",dream=True,
                          key=h.hexdigest(),seconds=seconds,state=self._state(unit)))
