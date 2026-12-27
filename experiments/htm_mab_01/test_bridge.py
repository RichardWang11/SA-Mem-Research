from types import SimpleNamespace
import unittest

from .bridge_graph import connect, doc_entities, fact_pair
from .paired import Paired
from .test_offline import Cross, Encoder


def record(i, text, number):
    event = dict(event_id=f"e{i}", description=f"Event {i}", source_dia_ids=[str(number)])
    return (dict(block_id=i), dict(events=[event], features={}), text,
            [dict(source_id=number)], SimpleNamespace(session_id="history"))


class BridgeTests(unittest.TestCase):
    def test_slots(self):
        for text, expected in [
            ("The capital of France is Paris.", ("france", "paris")),
            ("The university where Ann was educated is Uni.", ("ann", "uni")),
            ("A works in the field of biology.", ("a", "biology")),
            ("The name of the current head of state in A is B.", ("a", "b")),
            ("The headquarters of Z is located in the city of X.", ("z", "x")),
            ("A was created by J. R. R. Tolkien.", ("a", "j. r. r. tolkien")),
            ("No relation.", (None, None))]:
            self.assertEqual(fact_pair(text), expected)

    def test_object_to_subject_only(self):
        data = [record(i+1, f"{i}. {s}", i) for i, s in enumerate(
            ["Alice was born in the city of Rome.", "Rome is located in the country of Italy.",
             "Alice speaks the language of Spanish.", "Bob was born in the city of Rome."])]
        index = Paired(data, Encoder(), Cross(), graph=False)
        self.addCleanup(index.close)
        connect(index, "factconsolidation_mh_262k")
        self.assertEqual([[j for j, _ in targets] for targets in index.events.edges], [[1], [], [], [1]])

    def test_document_alias_overlap(self):
        names = ["Example", "New York", "New York City", "Alice (author)", "Pat (film)", "Pat (writer)"]
        bodies = ["New York City and Alice met Pat in Malice.", "Nothing.", "", "", "", ""]
        data = [record(i, f"Document {i}:\n{name}\n{body}\n", i)
                for i, (name, body) in enumerate(zip(names, bodies), 1)]
        entities = doc_entities(data)
        self.assertEqual(entities["e1"][1], ["Alice (author)", "New York City"])

    def test_exclude_self_and_same_block(self):
        a = record(1, "Document 1:\nAlpha\nAlpha meets Beta.\nDocument 2:\nBeta\nBeta visits Alpha.", 1)
        b = record(2, "Document 3:\nGamma\nUnrelated.", 3)
        a[1]["events"].append(dict(event_id="e3", description="Beta", source_dia_ids=["2"]))
        a[3].append(dict(source_id=2))
        index = Paired([a, b], Encoder(), Cross(), graph=False)
        self.addCleanup(index.close)
        labels = connect(index, "ruler_qa2_421K")
        self.assertEqual(labels["e1"][1], ["Beta"])
        self.assertFalse(any(index.events.edges))
