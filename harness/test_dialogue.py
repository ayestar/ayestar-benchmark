import json,unittest
from named_dialogue import NamedDialogue,render
from memory_bench.utils import count_tokens
class Dialogue(unittest.TestCase):
    def test_speakers(self):
        data=[dict(speaker="A",text="later",query="DO NOT INCLUDE",dia_id="D2"),
              dict(speaker="B",text="earlier",blip_caption="egret")]
        turns=NamedDialogue._turns(json.dumps(data))
        self.assertNotIn("DO NOT INCLUDE",str(turns))
        source=dict(message_id="t10",content=turns[0]["content"],before=[dict(message_id="t2",content=turns[1]["content"])])
        hit=dict(type="episode",content="test",source=source,conversation_id="c",recorded_at="2023-01-01")
        text=render([hit,hit])[0].content
        self.assertEqual(text.count("A: later"),1)
        self.assertLess(text.index("B: earlier"),text.index("A: later"))
        self.assertIn("egret",text)
        self.assertEqual(render([]),[])
    def test_budget(self):
        results=render([dict(type="wiki_section",wiki_title="abc",content=f"{i} "+("word "*100)) for i in range(2000)])
        self.assertLessEqual(count_tokens("## Memory 1\n"+results[0].content),15360)

