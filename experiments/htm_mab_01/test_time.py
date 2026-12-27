import unittest

from .run_time import DOC, render


class TimeTest(unittest.TestCase):
    def setUp(self):
        self.blocks = {i: f"{i}. Sentence {i}. 123. Still text.\n" for i in (1, 5, 819, 3648, 11010)}
        self.selected = [3648, 819, 11010, 5, 1]

    def test_order(self):
        for arm in ("E", "F1", "F2", "F12"):
            context, info = render(self.blocks, self.selected, arm)
            expected = sorted(self.selected) if arm in ("F1", "F12") else self.selected
            self.assertEqual(info["blocks"], expected)
            self.assertEqual(info["facts"], 5)
            self.assertEqual(context.count("123. Still text."), 5)
            self.assertEqual(context.count("[Observation Time: T"), 5 if "2" in arm else 0)
            if "2" in arm:
                self.assertIn("[Observation Time: T00819] Sentence 819.", context)
                self.assertIn("[Observation Time: T11010] Sentence 11010.", context)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            render(self.blocks, self.selected[:-1], "F1")
        self.blocks[819] += "3648. Duplicate.\n"
        with self.assertRaises(ValueError):
            render(self.blocks, self.selected, "F12")

    def test_no_truncation(self):
        self.blocks[819] += " text" * 4000
        with self.assertRaises(ValueError):
            render(self.blocks, self.selected, "F2")

    def test_multiline_block(self):
        raw = "Here is a list of facts:\n0. Zero.\n1. Sentence 1. 123. Still text.\n"
        self.blocks[1] = raw
        f, info = render(self.blocks, self.selected, "F12")
        self.assertEqual(info["facts"], 6)
        self.assertTrue(f.startswith("Here is a list of facts:\n[Observation Time: T00000] Zero."))
        self.assertEqual(f.count("Here is a list of facts:"), 1)

    def test_unordered_facts_inside_block(self):
        self.blocks[819] += "300. Out of order.\n"
        with self.assertRaises(ValueError):
            render(self.blocks, self.selected, "F1")


class DocumentTimeTest(unittest.TestCase):
    def setUp(self):
        self.blocks = {i: f"Document {i}:\nTitle {i}\nA mention of Document 1: stays.\n"
                       for i in (1, 2, 4, 5, 6)}
        self.blocks[2] += "Document 3:\nMore.\n"
        self.selected = [6, 2, 1, 4, 5]

    def test_document_roundtrip(self):
        for arm in ("E", "F1", "F2", "F12"):
            text, info = render(self.blocks, self.selected, arm, DOC)
            order = sorted(self.selected) if "1" in arm else self.selected
            self.assertEqual(info["blocks"], order)
            self.assertEqual(info["documents"], 6)
            self.assertEqual(text.count("[Observation Time:"), 6 if "2" in arm else 0)
            if "2" in arm:
                self.assertIn("Document 3: [Observation Time: T00003]\nMore.", text)
                for n in range(1, 7):
                    text = text.replace(f" [Observation Time: T{n:05d}]", "")
            self.assertEqual(text, "\n\n".join(self.blocks[i] for i in order))

    def test_duplicate_or_missing(self):
        for bad in ("Document 3:\nDuplicate.", "Title only"):
            self.blocks[4] = bad
            with self.assertRaises(ValueError):
                render(self.blocks, self.selected, "F12", DOC)
