import unittest
from unittest.mock import patch
from types import SimpleNamespace
from contextlib import nullcontext
from hybrid import blocks,keywords,Hybrid
class Tests(unittest.TestCase):
    def test_keywords(self):
        self.assertEqual(keywords("When did I see Alice at Alice's table?"),["see","alice","table"])
    def test_rank_and_order(self):
        r=dict(type="episode",id="ep",conversation_id="c",recorded_at="2021",content="trip",
            captured_after="t11",source=dict(message_id="t11",role="assistant",content="later",
            before=[dict(message_id="t2",role="user",content="earlier")]))
        docs=blocks([r,dict(r,id="ep2",content="work"),dict(r,conversation_id="d")])
        self.assertEqual(len(docs),2)
        self.assertLess(docs[0].content.index("earlier"),docs[0].content.index("later"))
        self.assertEqual(docs[0].content.count("earlier"),1)
        self.assertEqual(blocks([r],5),[])
    def test_one_call(self):
        p=object.__new__(Hybrid)
        p._unit=lambda uid:nullcontext(SimpleNamespace(s1="test"))
        with patch("hybrid._mcp_call",return_value={"results":[]}) as m:
            self.assertEqual(p.retrieve("first name"),([],None))
            m.assert_called_once_with("test","recall",dict(query="first name",keywords=["first","name"],limit=1024))
        with self.assertRaises(RuntimeError):
            p.ingest([])

