import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .adapter import digest
from .baseline import save
from .score_subject import original_receipt

from .diagnose_subject import compare_coverage, coverage, paired, price


class PairedDiagnostics(unittest.TestCase):
    def test_no_discordance(self):
        result = paired([(True, True)] * 55 + [(False, False)] * 45)
        self.assertEqual(result["A"], 55)
        self.assertEqual(result["mcnemar_p"], 1)
        low, high = result["paired_95_conservative_pp"]
        self.assertLess(low, 0)
        self.assertGreater(high, 0)

    def test_direction_and_p(self):
        result = paired([(True, False)] + [(False, True)] * 7 + [(False, False)] * 92)
        self.assertEqual(result["delta_pp"], 6)
        self.assertAlmostEqual(result["mcnemar_p"], 18/256)

    def test_missing_group_stale_and_alternatives(self):
        required = [[1], [2, 3]]
        ids = {1: 41, 2: 42, 3: 43, 4: 44}
        a = coverage(required, [4], ids, [41, 44])
        c = coverage(required, [4], ids, [41, 43])
        self.assertEqual(a["recall"], .5)
        one = dict(id="q", A=dict(top40=a), C=dict(top40=c))
        report = compare_coverage([one], "top40")
        self.assertEqual(report["complete"]["wins"], 1)
        self.assertEqual(report["new"]["questions"], ["q"])
        self.assertEqual(report["A"]["questions_with_stale"], 1)
        self.assertEqual(report["C"]["questions_with_stale"], 0)

    def test_exact_pre_repair_hit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cache").mkdir()
            (root / "full").mkdir()
            request = dict(model="reader", temperature=0, messages=[dict(role="user", content="text")])
            receipt = dict(key=digest(request), text="answer")
            save(root / "cache" / (receipt["key"] + ".json"), receipt)
            save(root / "full" / "q.json", dict(trace=dict(qa_pair_id="q"), request=request, result=receipt))
            self.assertEqual(original_receipt(root, "q", request), receipt)
            self.assertIsNone(original_receipt(root, "q", dict(request, temperature=1)))
            save(root / "cache" / (receipt["key"] + ".json"), dict(receipt, text="other"))
            with self.assertRaises(ValueError):
                original_receipt(root, "q", request)

    def test_cached_price(self):
        usage = dict(prompt_tokens=200, cached_tokens=150, completion_tokens=10)
        self.assertAlmostEqual(price(usage, dict(input=2, cached_input=1, output=5)), .0003)
