"""Guard the distinction between subject equality and generic entity overlap."""
from types import SimpleNamespace
import unittest

import numpy as np

from .paired import htm, Paired
from .subject_graph import fact_subject, fact_keys, title_keys, connect
from .test_offline import history, Cross, Encoder
from .run_subject import search, recall


class SubjectGraph(unittest.TestCase):
    def test_fact_slots(self):
        self.assertEqual(fact_subject("The author of Dune is Frank Herbert."), "dune")
        self.assertEqual(fact_subject("The type of music that A plays is rock."), "a")
        self.assertEqual(fact_subject("The univeristy where J was educated is Y."), "j")
        self.assertEqual(fact_subject("The capital of France is Paris."), "france")
        self.assertEqual(fact_subject("France is located in Europe."), "france")
        self.assertIsNone(fact_subject("Unparsed text."))

    def test_provenance_over_paraphrase(self):
        b = (None, {"events": [dict(event_id="a", description="Bob wrote Dune.", source_dia_ids=["0"])]},
             "Here is a list of facts:\n0. The author of Dune is Bob.\n1. Bob was born in X.", [], None)
        self.assertEqual(fact_keys([b]), {"a": "dune"})

    def test_titles(self):
        descriptions = ["New York City is large.", "New York Times has a story.",
                        "We visited New York.", "The film is set in York.", "NEW YORK was founded."]
        events = [dict(event_id=i, description=d) for i, d in enumerate(descriptions)]
        text = "Document 1:\nNew York\n...\nDocument 2:\nNew York City\n..."
        self.assertEqual(title_keys([(None, dict(events=events), text, [], None)]),
                         {0: "new york city", 1: None, 2: None, 3: None, 4: "new york"})

    def test_edge_limits(self):
        graph = htm.Events(list(history()), Encoder(), graph=False)
        n = len(graph.events)
        keys = ["x"] * n
        keys[1] = None
        graph.vectors[2] = np.array([-1., 0.])
        groups = [0, 1, 2, 0] + list(range(4, n))
        links = graph.group_edges(keys, groups)
        self.assertEqual(len(links[0]), 5)
        self.assertFalse(any(j in (0, 1, 2, 3) for j, _ in links[0]))
        self.assertFalse(links[1])
        self.assertEqual([graph.events[j][0] for j, _ in links[0]], ["e10", "e11", "e12", "e13", "e14"])

    def test_same_session_new_block_and_filter(self):
        records = []
        for i, (b, m, _, refs, _) in enumerate(history()):
            name = "Alice" if i in (0, 40) else f"Person{i}"
            records.append((b, m, f"Document {i}:\n{name}", refs, SimpleNamespace(session_id="one")))
        index = Paired(records, Encoder(), Cross(), graph=False)
        self.addCleanup(index.close)
        source = "ruler_qa2_421K"
        pool = set(range(41))
        old, _, _ = index.query(source, "test", pool)
        self.assertFalse(any(index.events.edges))
        subjects = connect(index, source)
        mapping = dict(zip([e[0] for e in index.events.events], subjects, strict=True))
        rec = recall(index, "test", pool, old)
        arm, _ = search(index, source, "test", pool, rec, mapping)
        self.assertEqual(arm["graph"], [41])
        self.assertEqual(arm["paths"][0]["subject"], "alice")
        self.assertIn(41, arm["candidates"])
        self.assertNotIn(41, old["A"]["candidates"])
        self.assertFalse(index.events.expand(rec[2], [0], pool - {40}, [0])[0])
        self.assertFalse(index.events.expand(rec[2], [0], pool, [0, 40])[0])
