import unittest, tempfile, json, os
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from regrade import rows,validate,ANSWER
from report import interval
from memory_bench.memory.ayestar import AyestarMemoryProvider as Provider

class Checks(unittest.TestCase):
    def provider(self):
        with patch.dict(os.environ,AYESTAR_DATABASE_URL="postgres://mem:mem@127.0.0.1:55432/mem",AYESTAR_BIN_DIR="/tmp",AYESTAR_REPO=".",AYESTAR_RUN_ID="trackatest"):
            return Provider()

    def test_database(self):
        with patch.dict(os.environ,AYESTAR_DATABASE_URL="postgres://mem:mem@127.0.0.1:5432/mem",AYESTAR_BIN_DIR="/tmp"):
            with self.assertRaises(ValueError):Provider()

    def test_inputs(self):
        p=self.provider()
        self.assertNotIn("answer",p._network("id_answer_123"))
        self.assertNotEqual(p._network("test~2"),p._network("test-2"))
        turns=[{"role":"assistant","content":"one"},{"role":"user","content":"two"}]
        self.assertEqual(p._turns(json.dumps(turns)),turns)
        self.assertEqual(len(p._turns(json.dumps([{"speaker":"A","text":"hi"},{"speaker":"B","text":"hello"}]))),2)
        with self.assertRaises(ValueError):p._turns("plain text")

    def test_replay(self):
        p=self.provider()
        turns=[{"role":"user","content":"one"},{"role":"assistant","content":"two"},{"role":"user","content":"FUTURE"}]
        doc=SimpleNamespace(id="id_answer_123",content=json.dumps(turns),messages=None,timestamp=None)
        contexts=[]
        def respond(msgs):
            contexts.append(json.dumps(msgs))
            return [],{}
        with patch("memory_bench.memory.ayestar._post") as post,patch.object(p,"_assistant",respond),patch.object(p,"_record"):
            p._ingest_session(SimpleNamespace(s1="test",network="n"),doc)
            self.assertNotIn("answer",post.call_args.args[1]["conversation_id"])
        self.assertEqual(len(contexts),2)
        self.assertNotIn("FUTURE",contexts[0])
        self.assertIn("FUTURE",contexts[1])

    def test_pending(self):
        p=self.provider()
        with patch.object(p,"_pending",return_value=(1,None)),patch.object(p,"_dreamer") as dream:
            with self.assertRaises(RuntimeError):p._settle(SimpleNamespace(network="test"))
            self.assertEqual(dream.call_count,2)

    def test_scores(self):
        with self.assertRaises(ValueError):rows([dict(query_id="a")]*2)
        with self.assertRaises(ValueError):validate(dict(oracle=False,answer_llm=ANSWER,total_queries=1,results=[dict(query_id="a")]),{"b":{}})
        lo,hi=interval(21,24)
        self.assertAlmostEqual(lo,.69,2)
        self.assertAlmostEqual(hi,.96,2)
if __name__=="__main__": unittest.main()
