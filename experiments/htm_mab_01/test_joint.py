import unittest
from .run_joint import eligible, pack, pair_text, select


class Paths(unittest.TestCase):
    def setUp(self):
        self.history = [({"block_id": i}, {}, "block " + str(i), [], None) for i in range(1, 10)]
        self.lookup = {i: i-1 for i in range(1, 10)}
        self.arm = dict(selected=[1, 2, 3, 4, 5], candidates=list(range(1, 9)), paths=[
            dict(seed=s, target=t, score=1./t, seed_source=str(s),
                 target_source=str(t), edge="object_to_subject")
            for s, t in [(1, 6), (2, 7), (3, 8), (1, 9), (4, 5), (2, 3)]])

    def test_protected_prefix_and_candidate_limit(self):
        self.assertEqual([p["target"] for p in eligible(self.arm)], [6, 7, 8])
        selected, _ = pack(self.arm, eligible(self.arm), self.history, self.lookup)
        self.assertEqual(selected["selected"], [1, 2, 3, 6, 7])

    def test_no_paths_and_identical_sets(self):
        self.assertEqual(pack(self.arm, [], self.history, self.lookup)[0]["selected"], self.arm["selected"])
        selected, _ = pack(self.arm, [dict(target=5), dict(target=4)], self.history, self.lookup)
        self.assertEqual(selected["selected"], self.arm["selected"])

    def test_overflow(self):
        self.history[5] = ({"block_id": 6}, {}, "long " * 5000, [], None)
        selected, text = pack(self.arm, eligible(self.arm), self.history, self.lookup)
        self.assertEqual(selected["selected"], [1, 2, 3, 7, 8])
        self.assertNotIn("long", text)

    def test_joint_vs_propagation(self):
        class Model:
            tokenizer = None
            def score(self, question, keys, windows):
                return {i: float(i) for i in keys}
        texts = {(i, str(i)): f"{i}. Statement." for i in range(1, 10)}
        self.assertEqual(pair_text(self.arm["paths"][0], texts, None), "1. Statement.\n6. Statement.")
        e, g, _ = select(self.arm, "q", self.history, self.lookup, texts, Model())
        self.assertEqual(e["selected"], [1, 2, 3, 8, 7])
        self.assertEqual(g["selected"], [1, 2, 3, 6, 7])
