from unittest import TestCase
from unittest.mock import Mock

from ..common import HERE, load, rows
from ..evaluation.conditional import evaluate
from ..retrieval.gating import BridgeGate, conditional, longest


class GateTests(TestCase):
    def test_saved_policies(self):
        report, actions = evaluate()
        self.assertEqual(report, load(HERE / "results/conditional.json"))
        self.assertEqual(len(actions), 400)
        expected = {
            "budget": (184, 238, 26),
            "held_out": (185, 236, 24),
            "positive": (260, 238, 26),
        }
        for mode, values in expected.items():
            r = report["policies"][mode]["overall"]
            self.assertEqual((r["calls"], r["correct"], r["correct_actions"]), values)
            self.assertEqual(r["top5"]["n"], 275)

    def test_nominal_and_visibility(self):
        gate = BridgeGate(
            {1: [0], 2: [1]},
            [("x", 1, "Alice joined Orion"), ("y", 2, "Orion headquarters")],
            [["orion"], ["orion"]],
            [["alice"], []],
            [["alice"], ["orion"]],
        )

        def score(q, visible):
            return gate.score(q, ["alice"], visible, [0.8, 0.3])

        self.assertEqual(score("Alice", [1])["options"][0]["role"], "nominal")
        self.assertEqual(score("Alice Orion", [1])["score"], 0)
        self.assertEqual(score("Alice", [1, 2])["score"], 0)
        self.assertEqual(longest(["new", "new york", "york"]), ["new york"])

    def test_expand_at_most_once(self):
        q = Mock()
        q.flat.return_value = [1, 2, 3, 4, 5]
        q.expand.return_value = {"selected": [1, 2, 3, 6, 7]}
        g = Mock()
        g.score.return_value = {"score": 0.5}
        self.assertEqual(conditional(q, g, [], 0.5)["action"], "direct")
        q.expand.assert_not_called()
        self.assertEqual(conditional(q, g, [], 0.49)["action"], "expand")
        q.expand.assert_called_once_with()

    def test_real_paths(self):
        _, table = evaluate()
        data = {t["id"]: t for t in rows(HERE / "results/paired.jsonl")}
        aligned = 0
        for r in table:
            if r["budget"] == "expand":
                aligned += any(
                    (r["anchor"], r["bridge"]) == (p["seed_event"], p["kw"])
                    for p in data[r["id"]]["paths"][:2]
                )
        self.assertEqual(aligned, 111)
