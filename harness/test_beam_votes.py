import unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from regrade import MODEL
from memory_bench.dataset import get_dataset
from beam_votes import install
class Votes(unittest.TestCase):
    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            ds=get_dataset("beam")
            install(ds,Path(d))
            r=SimpleNamespace(query_id="q",query="question",answer="same",meta=dict(question_category="other",rubric=["A","B"]))
            llm=Mock(model_id="gemini:"+MODEL)
            llm.generate.side_effect=[{"score":0.0},TimeoutError("network"),{"score":1.0}]
            with self.assertRaises(RuntimeError):ds.score_result(r,llm)
            self.assertEqual(ds.score_result(r,llm),.5)
            self.assertEqual(ds.score_result(r,llm),.5)
            self.assertEqual(llm.generate.call_count,3)
            r.answer="different"
            with self.assertRaises(ValueError):ds.score_result(r,llm)

