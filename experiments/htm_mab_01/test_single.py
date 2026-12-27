import unittest
from datetime import datetime
from types import SimpleNamespace
import numpy as np

from retrieval.query_pasing_byllm import _m_last_n
from .adapter import m1
from .run_single import DOCUMENT, FACT, build_graph, timed
from .score_single import verify
from .paired import fuse


class SingleHop(unittest.TestCase):
    def test_relative_time_out_of_range(self):
        self.assertEqual(m1.event_bounds("over the past 6000 years", "Unknown"), (None, None))
        self.assertEqual(m1.event_bounds("last 7000 years", "Unknown"), (None, None))
        anchor = datetime(2000, 8, 3)
        self.assertIsNone(_m_last_n("last 2001 years", anchor))
        self.assertIsNotNone(_m_last_n("last 2000 years", anchor))
        self.assertEqual(m1.event_bounds("last 2 years", "2000-08-03"), ("1999-01-01", "2000-08-03"))

    def test_document_no_title(self):
        h = [({}, {"events": [{"event_id": str(i), "source_dia_ids": [str(i)]}]},
              f"Document {i}:\nJust paragraph {i}.", [{"source_id": i}], None) for i in (1, 2)]
        g = SimpleNamespace(events=[("1", 0), ("2", 1)], vectors=np.eye(2))
        _, metrics = build_graph(SimpleNamespace(events=g, history=h), DOCUMENT)
        self.assertEqual(metrics["edges"], 0)
        self.assertFalse(h[-1][2].endswith("\n"))

    def test_time_render_and_cache(self):
        trace = {"A": dict(selected=[4, 3, 2, 1, 0]), "E": dict(selected=[1, 2, 0, 4, 3])}
        for source in (FACT, DOCUMENT):
            blocks = {i: f"{i}. Example.\n" if source == FACT else f"Document {i+1}:\nTest.\n"
                      for i in range(5)}
            p = timed(blocks, source, "What?", trace)
            self.assertEqual(p["A"], p["E"])
            self.assertEqual(p["A"]["request"]["max_tokens"], 10 if source == FACT else 50)
            self.assertEqual(p["A"]["request"]["messages"][1]["content"].count("Observation Time:"), 5)

    def test_invalid_joint_input(self):
        h = [({"block_id": i}, {}, str(i), [], None) for i in range(1, 8)]
        ids = list(range(1, 8))
        a = dict(candidates=fuse(ids, ids), selected=ids[:5])
        d = dict(**a, paths=[], graph=[])
        t = dict(A=a, D=d, E=dict(ranked=[], selected=[1,2,3,4,6]), lexical=ids, dense=ids)
        with self.assertRaises(ValueError):
            verify(t, h, {i:i-1 for i in ids})
