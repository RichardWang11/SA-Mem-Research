import unittest
from .repair_sources import align, repair_block, m1


class SourceRepair(unittest.TestCase):
    def test_ambiguous_or_invented(self):
        facts = {1: "A.", 2: "A."}
        for desc in ("A.", "Unrelated."):
            with self.assertRaises(ValueError):
                list(align(facts, [dict(description=desc, source_ids=[1])], set()))

    def test_unique_rephrasing(self):
        facts = {9: "The univeristy where Jane was educated is X.", 10: "Bob was born in Y."}
        events = [dict(description="Jane was educated at X.", source_ids=[8])]
        self.assertEqual(list(align(facts, events, set())), [(9, "template")])

    def test_restore_and_preserve(self):
        from collections import Counter
        facts = {101: "A.", 102: "B.", 103: "C."}
        messages = {i: dict(role="user", time="Unknown", dia_id=str(i-1), text=f"{i-1}. {s}")
                    for i, s in facts.items()}
        session = m1.Session("test", "history", "Unknown", "Unknown", [])
        block = dict(block_id=4, coverage=dict(session_id="history", start_idx=101, end_idx=103))
        response = dict(topic="", keywords=[], events=[
            dict(description=desc, type="STATE", source_ids=[i])
            for desc, i in zip(facts.values(), (100, 101, 103))])
        original = m1.format_block(session, block, messages, response)
        fixed, log = repair_block(session, block, messages, facts, response, original, set(), Counter())
        self.assertEqual([r["action"] for r in log], ["restored", "relinked", "unchanged"])
        self.assertEqual(fixed["events"][1]["source_dia_ids"], ["101"])
        self.assertEqual(fixed["events"][1]["event_id"], original["events"][0]["event_id"])
        self.assertEqual(original["events"][0]["source_ids"], [101])
        self.assertEqual(response["events"][0]["source_ids"], [100])
