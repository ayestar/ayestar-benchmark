import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock
from memory_bench.models import Document, Query
from memory_bench.dataset import get_dataset
from batch_track import stage,accept,dispatch,tick,grade,load,digest,request,sha,save,ANSWER

class BatchChecks(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.ds=get_dataset("longmemeval")
        self.q=Query("id","What color?",[],["red"],"abc",{"question_type":"single-session-user"})
        self.key=sha("id")
        self.path=self.root/("input-"+self.key+".json")
        class Memory:
            called=0
            async def async_retrieve(self,*args,**kwargs):
                self.called+=1
                return [Document("d","red")],None
        self.memory=Memory()
        stage(self.ds,"s",self.q,self.memory,self.path)
    def test_prompt(self):
        data=load(self.path)
        self.assertEqual(self.memory.called,1)
        self.assertEqual(data["context"],"## Memory 1\nred")
        expected=self.ds.build_rag_prompt(self.q.query,data["context"],"open","s",None,self.q.meta)
        req=request(data["prompt"],self.key)
        self.assertEqual(req.contents[0].parts[0].text,expected)
        self.assertEqual(req.config.temperature,0.)
        self.assertEqual(req.config.response_schema.required,["reasoning","answer"])
    def test_resume(self):
        client=Mock()
        client.batches.create.return_value=Obj(name="jobs/1")
        self.assertFalse(tick(client,self.root,True))
        response=Obj(usage_metadata=Obj(total_token_count=14,prompt_token_count=9,cached_content_token_count=0),
            model_version=ANSWER,text=json.dumps(dict(answer="red",reasoning="ok")))
        row=Obj(metadata={"key":self.key},error=None,response=response)
        client.batches.get.return_value=Obj(state=Obj(name="JOB_STATE_SUCCEEDED"),dest=Obj(inlined_responses=[row]))
        self.assertTrue(tick(client,self.root,True))
        self.assertTrue(tick(client,self.root,True))
        client.batches.create.assert_called_once()
        judge=Mock()
        judge.score.return_value=Obj(correct=False,reason="test")
        grade(self.root,self.key,self.q,self.ds,judge)
        self.assertFalse(load(self.root/("grade-"+self.key+".json"))["correct"])
        self.assertEqual(self.memory.called,1)
        with self.assertRaises(ValueError):
            accept(self.root,dict(inputs={self.key:digest(self.path)}),[row,row])
    def test_lost_receipt(self):
        client=Mock()
        client.batches.create.side_effect=TimeoutError()
        client.batches.list.return_value=[]
        with self.assertRaises(TimeoutError):
            tick(client,self.root,True)
        with self.assertRaises(RuntimeError):
            tick(client,self.root,True)
        client.batches.create.assert_called_once()

