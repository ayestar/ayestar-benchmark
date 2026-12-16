import copy,datetime,json,tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
from long_history import LongProvider
from memory_bench.memory.ayestar import AyestarMemoryProvider
from memory_bench.models import Document

class LongHistoryTest(unittest.TestCase):
    def test_resume(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        unit=SimpleNamespace(network="fixture",s1="fixture")
        docs=[Document(id=str(i),content="placeholder",messages=[
            dict(role="user",content=str(i)),dict(role="assistant",content="ok"),
            dict(role="user",content="and?"),dict(role="assistant",content="more")],
            timestamp=f"2020-01-0{i+1}T00:00:00+00:00") for i in range(3)]
        episodes=[]
        uploads=set()
        calls=[]
        checks=[]
        def provider():
            p=object.__new__(LongProvider)
            p.logs=Path(temp.name)
            p.dream=True
            p._usage_lock=threading.Lock()
            p.capture_model="model"
            p.capture_effort="low"
            p._state=lambda u:[len(episodes),4*len(uploads),0,len(episodes)]
            p._sql=lambda stmt,params:[(1,)]
            def supervise(unit,now,next_wiki):
                checks.append((now.day,next_wiki[0].day if next_wiki[0] else None))
                next_wiki[0]=now+datetime.timedelta(days=1)
            p._supervise=supervise
            p._settle=lambda u:None
            p.host=object()
            p.initialize()
            return p
        def post(url,body):
            uploads.add(body["conversation_id"])
        def remember(url,tool,args):
            episodes.append(args["content"])
            return {"id":str(len(episodes))}
        def respond(msgs):
            calls.append(copy.deepcopy(msgs))
            if len(calls)==4:
                raise TimeoutError("network")
            return [dict(type="function_call",name="remember",call_id="a"+str(len(calls)),
                    arguments=json.dumps(dict(content="entry")))],dict(input_tokens=25)
        with patch("memory_bench.memory.ayestar._post",side_effect=post),patch("memory_bench.memory.ayestar._mcp_call",side_effect=remember),patch.object(AyestarMemoryProvider,"_assistant",side_effect=respond):
            p=provider()
            with self.assertRaises(TimeoutError):
                p._ingest_unit(unit,docs)
            self.assertEqual(len(episodes),3)
            altered=copy.deepcopy(docs)
            altered[0].messages[0]["content"]="changed"
            with self.assertRaises(ValueError):
                provider()._ingest_unit(unit,altered)
            episodes.append("unexpected")
            with self.assertRaises(ValueError):
                provider()._ingest_unit(unit,docs)
            episodes.pop()
            p=provider()
            def settled(unit):
                p._state=lambda u:[len(episodes),4*len(uploads),0,0]
            p._settle=settled
            p._ingest_unit(unit,docs)
            self.assertEqual(calls[3],calls[4])
            self.assertEqual(len(episodes),6)
            self.assertEqual(len(calls),7)
            self.assertEqual(checks,[(1,None),(2,2),(3,3)])
            records=[json.loads(l) for l in (p.logs/"usage.jsonl").read_text().splitlines()]
            caps=[r for r in records if r["stage"]=="capture"]
            self.assertEqual([r["input_tokens"] for r in caps],[50,50,50])
            self.assertEqual([r["notes"] for r in caps],[2,2,2])
            p._ingest_unit(unit,docs)
            self.assertEqual(len(calls),7)

