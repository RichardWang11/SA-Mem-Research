import unittest

from ..common import HERE, load, rows
from ..evaluation.verify import evidence, verify
from ..retrieval.ranking import choose, fuse, propagate


class Release(unittest.TestCase):
    def test_metrics(self):
        result = verify()
        self.assertEqual(result, load(HERE / "results/metrics.json"))
        self.assertEqual(result["Overall"]["entity"]["correct"], 242)
        self.assertEqual(result["Overall"]["flat"]["correct"], 217)

    def test_fact_updates(self):
        data = [
            t for t in rows(HERE / "results/paired.jsonl") if "factconsolidation_sh" in t["source"]
        ]
        self.assertEqual(evidence(data, lambda t: "entity", "head")["complete"], 80)
        changed = [t for t in data if not t["flat"]["correct"] and t["entity"]["correct"]]
        added = [
            t
            for t in changed
            if t["required"]
            and set(t["required"][0]).isdisjoint(t["flat"]["selected"])
            and set(t["required"][0]).intersection(t["entity"]["selected"])
        ]
        self.assertEqual(
            (len(changed), len(added), sum(t["matched_older"] for t in added)), (15, 9, 7)
        )
        support = [t for t in added if t["paths"][0]["target_block"] in t["required"][0]]
        self.assertEqual(
            (len(support), sum(t["paths"][0]["kind"] == "shared" for t in support)), (9, 8)
        )

    def test_fusion_and_fill(self):
        self.assertEqual(fuse([1, 2], [2, 3]), [2, 1, 3])
        self.assertEqual(choose([1, 2, 3, 4, 5], [])[0], [1, 2, 3, 4, 5])
        p = {"rerank": 2, "score": 0.1, "target_block": 6}
        self.assertEqual(choose([1, 2, 3, 4, 5], [p])[0], [1, 2, 3, 6, 4])

    def test_one_hop(self):
        graph = {
            "blocks": [1, 2, 3],
            "roles": [["a", ["b"]], ["b", ["c"]], ["c", []]],
            "edges": [[(1, 0.8)], [(2, 0.7)], []],
            "terms": [[], [], []],
        }
        p = propagate([0.9, 0.4, 0.2], graph, {1: [0]}, ["x", "y", "z"], [1], set())
        self.assertEqual(list(p), [2])
        self.assertEqual(p[2]["kw"], "b")
