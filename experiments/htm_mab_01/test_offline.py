import unittest
from types import SimpleNamespace
import numpy as np
from experiments import evaluate_locomo_htm as htm
from . import adapter, paired


class Encoder:
    def encode(self, texts):
        return np.array([[1., 0.] if t != "Alice destination" else [.01, .99995]
                         for t in texts], dtype=np.float32).reshape(-1, 2)


class Cross:
    tokenizer = None

    def score(self, question, candidates, windows):
        return {i: -i for i in candidates}


def history():
    for i in range(41):
        name = "Alice" if i in (0, 40) else f"Person{i}"
        text = "Header\nUnknown " + name + ": test"
        description = name + (" destination" if i == 40 else " test")
        events = [dict(event_id=f"e{i}", description=description)]
        yield ({"block_id": i + 1}, dict(features={}, events=[] if i == 39 else events), text, [],
               SimpleNamespace(session_id=str(i)))


class Offline(unittest.TestCase):
    def test_boundary(self):
        text = "Here is a list of facts:\n0. One.\n1. Two.\n2. Three."
        session, blocks = adapter.prepare("fact", text, ["Here is a list of facts: 0. One. 1.", "Two. 2. Three."])
        self.assertEqual([m["dia_id"] for m in session.messages], ["0", "1", "2"])
        self.assertEqual(session.start, "Unknown")
        self.assertEqual(blocks[0]["sources"][1]["first_chunk"], 1)
        self.assertEqual(blocks[0]["sources"][1]["ready_by_chunk"], 2)
        self.assertEqual("".join(m["text"] for m in session.messages), text)
        self.assertNotIn("question", adapter.request(session, blocks[0]))
        with self.assertRaises(ValueError):
            adapter.prepare("fact", text, ["wrong"])

    def test_document_reassembly(self):
        raw = "Document 1:\nA...B\n\nDocument 2:\nC"
        session, blocks = adapter.prepare("ruler", raw, ["Document 1: A... B Document", "2: C"])
        self.assertEqual(len(session.messages), 2)
        self.assertEqual([s["source_id"] for s in blocks[0]["sources"]], [1, 2])

    def test_oversized_round(self):
        raw = "Document 1:\n" + " word" * 3000 + "\nDocument 2:\nB"
        _, blocks = adapter.prepare("ruler", raw, [raw])
        self.assertEqual([b["coverage"]["start_idx"] for b in blocks], [1, 2])

    def test_rrf(self):
        self.assertEqual(paired.fuse([3, 2, 1], [2, 3]), htm.fuse([3, 2, 1], [2, 3]))
        self.assertEqual(paired.fuse([2], [1]), [1, 2])

    def pair(self, speakers):
        result = paired.Paired(list(history()), Encoder(), Cross(), native_speakers=speakers)
        self.addCleanup(result.close)
        return result

    def test_no_role_leak(self):
        pair = self.pair(False)
        self.assertFalse(any(pair.events.edges))
        trace, a, b = pair.query("factconsolidation_mh_32k", "test", range(41))
        self.assertEqual(a, b)
        self.assertEqual(trace["added"], [])
        self.assertIn("larger serial number", a["messages"][-1]["content"])
        self.assertEqual(len(trace["A"]["selected"]), 5)

    def test_positive_and_pool_exclusion(self):
        pair = self.pair(True)
        source = "ruler_qa2_421K"
        trace, _, _ = pair.query(source, "test", range(41))
        self.assertEqual(trace["added"], [41])
        self.assertEqual(trace["displaced"], [40])
        self.assertEqual(trace["B"]["paths"][0]["target_event"], "e40")
        restricted, a, b = pair.query(source, "test", range(40))
        self.assertEqual(restricted["B"]["paths"], [])
        self.assertEqual(a, b)
        self.assertEqual(pair.query(source, "test", range(41))[0]["B"]["request_key"],
                         trace["B"]["request_key"])

    def test_graph_path_can_lose_at_fusion(self):
        rows = list(history())
        rows[39][1]["events"] = [dict(event_id="e39", description="Person39 test")]
        pair = paired.Paired(rows, Encoder(), Cross(), native_speakers=True)
        self.addCleanup(pair.close)
        trace, _, _ = pair.query("ruler_qa2_421K", "test", range(41))
        self.assertEqual(trace["B"]["graph"], [41])
        self.assertEqual(trace["added"], [])

    def test_baseline_never_expands(self):
        pair = paired.Paired(list(history()), Encoder(), Cross(), native_speakers=True, graph=False)
        self.addCleanup(pair.close)
        self.assertFalse(any(pair.events.edges))
        trace, request, unused = pair.query("factconsolidation_mh_32k", "test", range(41))
        self.assertNotIn("B", trace)
        self.assertIsNone(unused)
        self.assertEqual(trace["A"]["seeds"], [])
        self.assertEqual(len(trace["dense"]), 40)
        self.assertEqual(trace["A"]["request_key"], adapter.digest(request))
        self.assertEqual(request["model"], paired.CONFIG["reader"])

    def test_official_score(self):
        from utils.eval_other_utils import default_post_process
        for response, correct in [("It is Taipei.", True), ("Paris", False)]:
            scores, _ = default_post_process({"output": response}, ["Taipei"])
            self.assertEqual(scores["substring_exact_match"], correct)
