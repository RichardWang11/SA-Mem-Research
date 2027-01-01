from unittest import TestCase

from ..evaluation.comparison import METHODS, RESULTS, collect, render, routing, versions


class ComparisonTests(TestCase):
    @classmethod
    def setUpClass(cls):
        paired = collect()
        cls.metrics = list(versions(paired))
        cls.routes = list(routing(paired))

    def test_published_summaries(self):
        for name, records, size in [
            ("versions.csv", self.metrics, 25),
            ("routing.csv", self.routes, 15),
        ]:
            self.assertEqual(len(records), size)
            self.assertEqual(render(records), (RESULTS / name).read_text(encoding="utf-8"))

    def test_matched_denominators(self):
        total = {r["method"]: r for r in self.metrics if r["task"] == "Overall"}
        self.assertEqual(tuple(total), METHODS)
        for row in total.values():
            self.assertEqual((row["questions"], row["paired"], row["evidence_n"]), (400, 399, 275))
        self.assertEqual([r["calls"] for r in total.values()], [0, 400, 400, 184, 185])
        self.assertEqual([r["correct"] for r in total.values()], [217, 229, 242, 238, 236])
        self.assertEqual([r["complete5"] for r in total.values()], [151, 170, 184, 177, 178])
        for row in self.metrics:
            if row["task"] == "SH-Doc":
                self.assertIsNone(row["retained"])
                if row["method"] == "legacy":
                    self.assertEqual((row["calls"], row["pairs"]), (100, 0))

    def test_action_replay_and_regeneration(self):
        for cohort, n, base in [("tool", 398, 217), ("common", 390, 212)]:
            group = {r["method"]: r for r in self.routes if r["cohort"] == cohort}
            self.assertEqual({r["n"] for r in group.values()}, {n})
            self.assertEqual(group["flat"]["correct"], base)
            self.assertEqual(group["entity"]["correct"], base + 25)
            self.assertEqual(group["tool_action"]["calls"], 2)
            self.assertEqual(group["tool_action"]["wins"], 0)
            self.assertEqual(group["tool_action"]["losses"], 0)
            self.assertEqual(group["agent"]["correct"], base + 7)
