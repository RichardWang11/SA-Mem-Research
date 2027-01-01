import unittest

import numpy as np

from ..graph.construction import construct
from ..graph.enrichment import enrich


class Graph(unittest.TestCase):
    def test_block_scope(self):
        sentences = [(1, "A", ["a"]), (1, "B", ["b"]), (2, "C", ["c"])]
        m = np.array([[0.6, 0.8], [0.8, 0.6], [1.0, 0.0]])
        self.assertEqual(
            enrich([("e", 1, "description")], [[]], sentences, np.array([[1.0, 0.0]]), m), [["b"]]
        )

    def test_subject_frequency_and_no_self_link(self):
        events = [(str(i), i + 1, "x") for i in range(200)]
        matrix = np.tile([1.0, 0.0], (200, 1))
        keys = [[], ["name"]] + [[] for _ in range(198)]
        mentions = [["name"] for _ in events]
        g = construct(events, keys, mentions, matrix)
        self.assertEqual(g["terms"][0], [])
        self.assertEqual(g["edges"][0], [(1, 1.0)])
        self.assertEqual(g["edges"][1], [])
        keys[2] = keys[3] = ["name"]
        self.assertEqual(construct(events, keys, mentions, matrix)["edges"][0], [])
