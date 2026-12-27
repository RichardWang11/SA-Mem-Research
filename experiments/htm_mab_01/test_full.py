import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import paired, baseline, adapter, preflight


class FullBaseline(unittest.TestCase):
    def test_vectors_keyed_by_text_and_order(self):
        calls = []
        class Stub:
            def encode(self, texts):
                calls.append(texts)
                return np.full((len(texts), 384), len(calls), dtype=np.float32)
        with TemporaryDirectory() as tmp:
            cache = paired.CachedEventEncoder(Stub(), Path(tmp))
            v = cache.encode(["a", "b"])
            np.testing.assert_array_equal(v, cache.encode(["a", "b"]))
            self.assertFalse(np.array_equal(v, cache.encode(["b", "a"])))
            self.assertEqual(len(calls), 2)

    def test_question_scope(self):
        row = dict(questions=list(range(100)), metadata=dict(qa_pair_ids=list(map(str,range(100)))))
        with patch.object(adapter, "load", return_value=row):
            smoke, audit = preflight.questions(None, "factconsolidation_mh_262k")
            full, other = preflight.questions(None, "factconsolidation_mh_262k", full=True)
        self.assertEqual(len(full), 100)
        self.assertEqual(len(smoke), 10)
        self.assertEqual(audit, other)
        self.assertEqual(full[:10], smoke)

    def test_rejected_result_and_offline_reuse(self):
        session, blocks = adapter.prepare("fact", "0. A.", ["0. A."])
        outputs = iter([{}, dict(topic="A", keywords=[], events=[dict(
            description="A.", source_ids=[1], type="STATE")])])
        def create(**payload):
            option = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(next(outputs))))
            return SimpleNamespace(model="stub", choices=[option], usage=None)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            cache.mkdir()
            first, _ = baseline.build(client, cache, session, blocks, 1)
            second, _ = baseline.build(None, cache, session, blocks, 1)
            self.assertEqual(first, second)
            self.assertEqual(len(list((cache.parent / "rejected").glob("*.json"))), 1)
