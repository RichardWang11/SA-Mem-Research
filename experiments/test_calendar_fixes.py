from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from experiments import locomo_d_single_window_v21 as sw
from experiments.locomo_d_soft_offline import leave_one_out
from experiments.rebuild_memblock import _lock_output, event_bounds
from retrieval.query_pasing_byllm import DateResolver, FastParser, QueryParser, _find_time_match


class CalendarTests(TestCase):
    def test_one_ago_matches_numeric_one(self):
        base = datetime(2024, 1, 11)
        for unit in ("day", "week", "month", "quarter", "year"):
            with self.subTest(unit=unit):
                numeric = DateResolver.resolve_match(f"1 {unit} ago", "RELATIVE_POINT", base)
                word = DateResolver.resolve_match(f"one {unit} ago", "RELATIVE_POINT", base)
                self.assertIsNotNone(word)
                self.assertEqual((word.start, word.end, word.boundary),
                                 (numeric.start, numeric.end, numeric.boundary))
        result = QueryParser(client=object()).parse("What activity did Evan start one year ago?", base)
        self.assertEqual(result.parse_source, "FAST")
        self.assertEqual((result.time_constraint.start, result.time_constraint.end),
                         ("2023-01-01", "2023-12-31"))

    def test_dated_what_is_uses_time(self):
        base = datetime(2024, 1, 11)
        parser = QueryParser(client=object())
        for q, intent, start in [
            ("What is Dave's new business venture as of 1 May, 2023?", "AS_OF", "2023-05-01"),
            ("What's the current status as at June 2023?", "AS_OF", "2023-06-01"),
            ("What is Jolene currently doing in June 2023?", "WINDOW", "2023-06-01"),
            ("What's the topic on 11 December, 2023?", "WINDOW", "2023-12-11"),
            ("What is the name of the puppy she got two weeks before August 11, 2023?",
             "WINDOW", "2023-07-28"),
        ]:
            with self.subTest(q=q):
                self.assertEqual(FastParser.try_parse(q, base)["intent"], intent)
                d = parser.parse(q, base)
                self.assertEqual((d.parse_source, d.intent, d.time_constraint.start), ("FAST", intent, start))
                self.assertTrue(d.use_interval_tree)
                self.assertNotEqual(d.time_axis, "NONE")

    def test_static_attributes_and_plans_do_not_trigger_filter(self):
        parser = QueryParser(client=object())
        for q, expected in [
            ("What is my blood type as of 1 May, 2023?", "STATIC"),
            ("What's my birthday?", "STATIC"),
            ("What is Dave's new business venture?", "STATIC"),
            ("What is Dave going to do in June 2023?", "PLANNING"),
            ("What is Dave planning to launch in June 2023?", "PLANNING"),
            ("Who might Dave meet in June 2023?", "PLANNING"),
        ]:
            with self.subTest(q=q):
                d = parser.parse(q, datetime(2024, 1, 11))
                self.assertEqual(d.intent, expected)
                self.assertFalse(d.use_interval_tree)

    def test_composites(self):
        for query, expected in [
            ("two weeks before August 11, 2023", "2023-07-28"),
            ("Monday before July 24, 2023", "2023-07-17"),
            ("on the Sunday before October 25, 2022", "2022-10-23"),
            ("Saturday after October 28, 2023", "2023-11-04"),
            ("one day after February 28, 2024", "2024-02-29"),
        ]:
            with self.subTest(query=query):
                match = _find_time_match(query, datetime(2024, 1, 1))
                self.assertEqual((match.start, match.end, match.boundary), (expected, expected, "POINT"))
        self.assertEqual(event_bounds("the week before 16 November 2023", "Unknown"),
                         ("2023-11-06", "2023-11-12"))
        self.assertEqual(event_bounds("last weekend before April 10, 2023", "Unknown"),
                         ("2023-04-08", "2023-04-09"))

    def test_calendar_week(self):
        for day in range(25, 32):
            for mod, s, e in [("last", "2023-12-23", "2023-12-24"),
                              ("this", "2023-12-30", "2023-12-31"),
                              ("next", "2024-01-06", "2024-01-07")]:
                self.assertEqual(event_bounds(mod + " weekend", f"2023-12-{day}"), (s, e))

    def test_reversed_range(self):
        self.assertEqual(event_bounds("between July 2023 and January 2023", "Unknown"),
                         ("2023-01-01", "2023-07-31"))
        self.assertIsNone(_find_time_match("from July 2023 to January 2023", datetime(2023, 3, 1)))

    def test_lock_release_and_contention(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / ".lock"
            with path.open("a+b") as a, path.open("a+b") as b:
                _lock_output(a)
                with self.assertRaises(OSError):
                    _lock_output(b)
            with path.open("a+b") as c:
                _lock_output(c)

    def test_single_arm(self):
        with patch("sys.argv", ["run", "eval", "--arms", "p2_block"]), \
                patch.object(sw, "build_and_score_arm") as run, patch.object(sw, "stage_report") as report:
            sw.main()
            run.assert_called_once_with("p2_block", "s3", True, "")
            report.assert_not_called()

    def test_holdout_not_used_for_selection(self):
        rows = [dict(meta=dict(lam=lam, tau=7), by_user_fc=fc)
                for lam, fc in [(1, {"0": 3, "1": 0}), (2, {"0": 0, "1": 2})]]
        self.assertEqual(leave_one_out(rows, ["0", "1"], 5)["oof_final_complete"], 0)

    def test_evidence_normalization_requires_all_sources(self):
        available = {"D1:2", "D3:4", "D5:6"}
        self.assertEqual(sw.replay.audit_locomo_sources(["D1:02; D:3:4 D5:6"], available), available)
        self.assertIsNone(sw.replay.audit_locomo_sources(["D1:2", "D"], available))
        self.assertIsNone(sw.replay.audit_locomo_sources(["D1:2", "D3:5"], available))

    def test_s3_trace_contains_added_candidate(self):
        bs = [({"block_id": i}, {}, str(i), {str(i)}) for i in range(41)]
        iv = [dict(session=None, events=[]) for _ in bs]
        d = datetime(2024, 1, 1).date()
        iv[-1]["session"] = (d, d)
        row = dict(user="u", kind="temporal", split="holdout", gold_sources=["40"], final_complete=False)
        result = sw.eval_variant("p0", ["q"], {"q": dict(source="QUERY", temporal=True,
            start=str(d), end=str(d))}, {"q": row}, {"q": row}, {"q": row}, {"u": bs}, {"u": iv},
            {"q": dict(cand_off=list(range(40)), lexical_full=[40], dense_all=[])},
            {"q": {i: 0.0 for i in range(41)}})
        pq = result["per_q"]["q"]
        self.assertEqual(pq["context_ids"][0], 40)
        self.assertIn(40, pq["candidate_ids"])
        self.assertNotIn(39, pq["candidate_ids"])
        self.assertTrue(pq["candidate_complete"])
        self.assertEqual(pq["candidate_recall"], 1.0)
