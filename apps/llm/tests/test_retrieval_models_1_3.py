"""Tests for the Model 1 and Model 3 run files.

Run from the repository root:
    python -m unittest discover -s apps/llm/tests -t .
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


class TestRetrievalModels1And3(unittest.TestCase):
    def test_model1_paragraph_top_k_and_papers_from_pool(self):
        from apps.llm.retrieval.model1_search import build_runs
        pool = {"1": [("A_1", 3.0), ("A_2", 2.0), ("B_1", 1.0)]}
        para, paper = build_runs(pool, top_k=2)
        self.assertEqual(para["1"], [("A_1", 3.0), ("A_2", 2.0)])
        self.assertEqual([p for p, _ in paper["1"]], ["A", "B"])

    def test_model3_scoring_with_cached_vectors(self):
        from apps.llm.retrieval import model3_rescore as m3
        with tempfile.TemporaryDirectory() as d:
            vecs = m3.ExpandedVectors(Path(d) / "v.npz", Path(d) / "v.json")
            vecs.add(["p_1", "p_2"], csr_matrix(np.array([[1.0, 0, 0], [0, 2.0, 0]], dtype=np.float32)))
            again = m3.ExpandedVectors(Path(d) / "v.npz", Path(d) / "v.json")     # reload from disk
            self.assertEqual(again.missing(["p_1", "p_3"]), ["p_3"])
            q = csr_matrix(np.array([[0, 1.0, 0]], dtype=np.float32))
            out = m3.score_candidates({"1": q}, {"1": [("p_1", 0), ("p_2", 0)]}, again)
            self.assertEqual(out["1"][0], ("p_2", 2.0))


if __name__ == "__main__":
    unittest.main()
